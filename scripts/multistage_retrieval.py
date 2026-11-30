"""Multi-stage retrieval pipelines: BM25 -> dense, and IVF-ANN -> BM25 -> LTR."""

from .ann_retrieval import IVFANNRetriever, BM25CandidateReranker, ANNThenBM25Retriever
import time
import torch

from .bm25_retrieval import BM25Retriever
from .dense_retrieval import DenseRetriever
from .evaluation import evaluate_recall
from .experiment.runner import ExperimentRun
from .text_utils import get_query_text


class BM25DenseRetriever:
    """Retrieve a BM25 shortlist, then rank only that shortlist by dense similarity."""
    def __init__(self, catalog, catalog_ids, bm25, dense, candidate_k=500):
        self.catalog_ids = list(catalog_ids)
        self.bm25 = bm25
        self.dense = dense
        self.candidate_k = candidate_k
        self.id_to_index = {item_id: i for i, item_id in enumerate(self.catalog_ids)}

    def generate_candidates(self, queries):
        return self.bm25.retrieve(queries, top_k=self.candidate_k)

    @torch.no_grad()
    def rerank(self, queries, candidates, top_k=10):
        query_embeddings = self.dense.model.encode(
            [get_query_text(q) for q in queries], batch_size=self.dense.batch_size,
            show_progress_bar=True, convert_to_tensor=True, normalize_embeddings=True
        )
        predictions, scores_out = {}, {}
        catalog_embeddings = self.dense.emb
        for i, query in enumerate(queries):
            qid = query["query_id"]
            candidate_ids = candidates[qid]
            indices = torch.tensor([self.id_to_index[x] for x in candidate_ids], device=catalog_embeddings.device)
            scores = query_embeddings[i] @ catalog_embeddings[indices].T
            order = torch.topk(scores, k=min(top_k, len(candidate_ids))).indices.cpu().tolist()
            predictions[qid] = [candidate_ids[j] for j in order]
            scores_out[qid] = [float(scores[j]) for j in order]
        return predictions, scores_out

    def retrieve(self, queries, top_k=10):
        candidates = self.generate_candidates(queries)
        predictions, _ = self.rerank(queries, candidates, top_k)
        return predictions


def run_bm25_dense_experiment(
    train_queries, catalog, catalog_ids, validation_queries, qrels_val,
    model_name=None, candidate_k=500, top_k=10, validation_query_limit=100,
    experiment_root="experiments", max_seq_length=512,
):
    """Evaluate BM25 shortlist + pretrained dense scoring (no training)."""
    from .config import BASE_MODEL_NAME
    model_name = model_name or BASE_MODEL_NAME
    selected_validation = list(validation_queries[:validation_query_limit]) if validation_query_limit else list(validation_queries)
    config = {
        "experiment_id": "BM25_DENSE_RERANK", "name": "BM25_candidates_dense_ranking",
        "candidate_generation": "BM25", "candidate_k": candidate_k,
        "reranking": "pretrained_dense_cosine", "model_name": model_name,
        "validation_query_limit": len(selected_validation), "max_seq_length": max_seq_length,
    }
    with ExperimentRun(config, experiment_root) as run:
        run.logger.info("Building BM25 and dense catalog representations")
        build_start = time.perf_counter()
        bm25 = BM25Retriever(catalog, catalog_ids)
        dense = DenseRetriever.from_pretrained(catalog, catalog_ids, model_name=model_name, max_seq_length=max_seq_length)
        retriever = BM25DenseRetriever(catalog, catalog_ids, bm25, dense, candidate_k=candidate_k)
        build_time = time.perf_counter() - build_start
        run.logger.info("Generating BM25 candidate shortlist")
        candidate_start = time.perf_counter()
        candidates = retriever.generate_candidates(selected_validation)
        candidate_time = time.perf_counter() - candidate_start
        candidate_metrics = evaluate_recall(candidates, qrels_val, k=candidate_k, show_progress=False)
        run.logger.info("Dense-ranking BM25 candidates")
        rank_start = time.perf_counter()
        predictions, scores = retriever.rerank(selected_validation, candidates, top_k=top_k)
        ranking_time = time.perf_counter() - rank_start
        metrics = evaluate_recall(predictions, qrels_val, k=top_k, show_progress=False)
        metrics.update({
            "CandidateRecall": candidate_metrics[f"Recall@{candidate_k}"],
            "candidate_k": candidate_k, "index_build_time_sec": round(build_time, 3),
            "candidate_generation_time_sec": round(candidate_time, 3),
            "dense_ranking_time_sec": round(ranking_time, 3),
            "inference_time_sec": round(candidate_time + ranking_time, 3),
            "inference_time_per_query_sec": round((candidate_time + ranking_time) / max(len(selected_validation), 1), 6),
            "n_validation_queries": len(selected_validation),
        })
        run.log_metrics(metrics); run.save_predictions(predictions, scores)
        run.logger.info("Experiment complete: %s", metrics)
    return predictions, metrics, retriever
