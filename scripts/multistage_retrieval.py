"""Two-stage candidate retrieval and neural reranking.

Stage 1: BM25 + dense retrieval, fused with Reciprocal Rank Fusion (RRF).
Stage 2: rerank only the fused candidate set with an LTRModel.
No token-level document embeddings are precomputed or stored.
"""
import time

import numpy as np

from .bm25_retrieval import BM25Retriever
from .dense_retrieval import DenseRetriever
from .evaluation import evaluate_recall
from .experiment.runner import ExperimentRun
from .ltr import train_ltr
from .text_utils import get_item_text, get_query_text


def reciprocal_rank_fusion(rankings, rrf_k=60, top_k=200):
    """Fuse multiple ranked ID lists. Earlier ranks receive larger RRF scores."""
    fused = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            fused[item_id] = fused.get(item_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused, key=fused.get, reverse=True)[:top_k]


class MultiStageRetriever:
    def __init__(
        self,
        catalog,
        catalog_ids,
        bm25_retriever,
        dense_retriever,
        reranker,
        candidate_k=200,
        retrieval_k=500,
        rrf_k=60,
        rerank_batch_size=32,
    ):
        if candidate_k < 1 or retrieval_k < candidate_k:
            raise ValueError("Require retrieval_k >= candidate_k >= 1")
        self.catalog_ids = list(catalog_ids)
        self.catalog_text = {
            item["item_id"]: get_item_text(item) for item in catalog
        }
        self.bm25 = bm25_retriever
        self.dense = dense_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.retrieval_k = retrieval_k
        self.rrf_k = rrf_k
        self.rerank_batch_size = rerank_batch_size

    def generate_candidates(self, queries):
        bm25_rankings = self.bm25.retrieve(queries, top_k=self.retrieval_k)
        dense_rankings = self.dense.retrieve(queries, top_k=self.retrieval_k)
        candidates = {}
        for query in queries:
            qid = query["query_id"]
            candidates[qid] = reciprocal_rank_fusion(
                [bm25_rankings[qid], dense_rankings[qid]],
                rrf_k=self.rrf_k,
                top_k=self.candidate_k,
            )
        return candidates

    def rerank(self, queries, candidates, top_k=10):
        predictions, prediction_scores = {}, {}
        for query in queries:
            qid = query["query_id"]
            candidate_ids = candidates[qid]
            candidate_texts = [self.catalog_text[item_id] for item_id in candidate_ids]
            scores = self.reranker.score_candidates(
                get_query_text(query),
                candidate_texts,
                batch_size=self.rerank_batch_size,
            )
            order = np.argsort(np.asarray(scores))[::-1][:top_k]
            predictions[qid] = [candidate_ids[index] for index in order]
            prediction_scores[qid] = [float(scores[index]) for index in order]
        return predictions, prediction_scores

    def retrieve(self, queries, top_k=10):
        candidates = self.generate_candidates(queries)
        predictions, _ = self.rerank(queries, candidates, top_k=top_k)
        return predictions


def run_multistage_experiment(
    architecture,
    objective,
    train_queries,
    catalog,
    catalog_ids,
    validation_queries,
    qrels_val,
    model_name=None,
    candidate_k=200,
    retrieval_k=500,
    rrf_k=60,
    top_k=10,
    max_train_queries=1000,
    negatives=4,
    epochs=1,
    batch_size=8,
    learning_rate=2e-5,
    max_length=256,
    rerank_batch_size=32,
    validation_query_limit=100,
    experiment_root="experiments",
):
    """Train one reranker and evaluate it behind a BM25+dense candidate stage."""
    from .config import BASE_MODEL_NAME

    model_name = model_name or BASE_MODEL_NAME
    selected_train = list(train_queries[:max_train_queries]) if max_train_queries else list(train_queries)
    selected_validation = (
        list(validation_queries[:validation_query_limit])
        if validation_query_limit
        else list(validation_queries)
    )
    config = {
        "experiment_id": "MULTISTAGE",
        "name": f"{architecture}_{objective}",
        "architecture": architecture,
        "training_method": objective,
        "objective": objective,
        "candidate_generation": ["BM25", "dense"],
        "fusion": "RRF",
        "candidate_k": candidate_k,
        "retrieval_k_per_method": retrieval_k,
        "rrf_k": rrf_k,
        "reranker": architecture,
        "token_embedding_cache": False,
        "max_train_queries": len(selected_train),
        "validation_query_limit": len(selected_validation),
        "negative_count": negatives,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "rerank_batch_size": rerank_batch_size,
    }

    with ExperimentRun(config, experiment_root) as run:
        run.logger.info("Training reranker on %d queries", len(selected_train))
        reranker, training_time = train_ltr(
            architecture=architecture,
            objective=objective,
            train_queries=selected_train,
            catalog=catalog,
            model_name=model_name,
            negatives=negatives,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            max_length=max_length,
        )

        run.logger.info("Building BM25 and dense candidate retrievers")
        build_started = time.perf_counter()
        bm25 = BM25Retriever(catalog, catalog_ids)
        dense = DenseRetriever.from_pretrained(
            catalog, catalog_ids, model_name=model_name, max_seq_length=max_length
        )
        retriever = MultiStageRetriever(
            catalog,
            catalog_ids,
            bm25,
            dense,
            reranker,
            candidate_k=candidate_k,
            retrieval_k=retrieval_k,
            rrf_k=rrf_k,
            rerank_batch_size=rerank_batch_size,
        )
        index_build_time = time.perf_counter() - build_started

        run.logger.info("Generating validation candidates")
        candidate_started = time.perf_counter()
        candidates = retriever.generate_candidates(selected_validation)
        candidate_generation_time = time.perf_counter() - candidate_started
        candidate_predictions = {
            qid: item_ids for qid, item_ids in candidates.items()
        }
        candidate_metrics = evaluate_recall(
            candidate_predictions, qrels_val, k=candidate_k, show_progress=False
        )

        run.logger.info("Reranking %d candidates per query", candidate_k)
        rerank_started = time.perf_counter()
        predictions, scores = retriever.rerank(
            selected_validation, candidates, top_k=top_k
        )
        rerank_time = time.perf_counter() - rerank_started
        metrics = evaluate_recall(predictions, qrels_val, k=top_k, show_progress=False)
        metrics.update({
            "CandidateRecall": candidate_metrics[f"Recall@{candidate_k}"],
            "candidate_k": candidate_k,
            "retrieval_k_per_method": retrieval_k,
            "training_time_sec": training_time,
            "index_build_time_sec": round(index_build_time, 3),
            "candidate_generation_time_sec": round(candidate_generation_time, 3),
            "rerank_time_sec": round(rerank_time, 3),
            "inference_time_sec": round(candidate_generation_time + rerank_time, 3),
            "inference_time_per_query_sec": round(
                (candidate_generation_time + rerank_time) / max(len(selected_validation), 1), 6
            ),
            "n_validation_queries": len(selected_validation),
        })
        run.log_metrics(metrics)
        run.save_predictions(predictions, scores)
        run.logger.info("Multi-stage experiment complete: %s", metrics)

    return predictions, metrics, retriever, reranker
