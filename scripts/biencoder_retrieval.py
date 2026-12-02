"""Standalone pretrained Bi-Encoder retrieval over the full product catalog.

Uses SentenceTransformers so each checkpoint's configured pooling module is
respected. No BM25 candidate generation, task-specific fine-tuning, or cached
embeddings on disk are involved.
"""
import gc
import time

import torch
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

from .config import DEVICE, EMBEDDING_BATCH_SIZE, RETRIEVAL_CHUNK_SIZE, TOP_K
from .evaluation import evaluate_recall
from .experiment.runner import ExperimentRun
from .text_utils import get_item_text, get_query_text


DEFAULT_BIENCODER_MODELS = {
    "msmarco_distilbert_v4": "sentence-transformers/msmarco-distilbert-base-v4",
    "msmarco_minilm_l6_cos_v5": "sentence-transformers/msmarco-MiniLM-L6-cos-v5",
    "msmarco_minilm_l12_cos_v5": "sentence-transformers/msmarco-MiniLM-L12-cos-v5",
    "msmarco_distilbert_cos_v5": "sentence-transformers/msmarco-distilbert-cos-v5",
}


class BiEncoderRetriever:
    """Encode queries and catalog items independently, then use cosine similarity."""

    def __init__(
        self,
        catalog,
        catalog_ids,
        model_name,
        max_seq_length=256,
        batch_size=EMBEDDING_BATCH_SIZE,
        chunk_size=RETRIEVAL_CHUNK_SIZE,
    ):
        if len(catalog) != len(catalog_ids):
            raise ValueError("catalog and catalog_ids must have equal lengths")

        self.device = str(DEVICE)
        self.ids = list(catalog_ids)
        self.batch_size = batch_size
        self.chunk_size = chunk_size
        self.model_name = model_name

        self.model = SentenceTransformer(model_name, device=self.device)
        self.model.max_seq_length = max_seq_length
        self.model.eval()

        item_texts = [get_item_text(item) for item in catalog]
        self.item_embeddings = self.model.encode(
            item_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_tensor=True,
            normalize_embeddings=True,
            convert_to_numpy=False,
        )

    @torch.no_grad()
    def retrieve(self, queries, top_k=TOP_K, return_scores=False):
        """Retrieve top-k items from the entire catalog for every query."""
        if top_k > len(self.ids):
            raise ValueError(f"top_k={top_k} exceeds catalog size={len(self.ids)}")

        query_texts = [get_query_text(query) for query in queries]
        query_embeddings = self.model.encode(
            query_texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_tensor=True,
            normalize_embeddings=True,
            convert_to_numpy=False,
        )

        predictions = {}
        scores_by_query = {}
        for start in tqdm(
            range(0, len(queries), self.chunk_size),
            desc="Full-catalog Bi-Encoder retrieval",
            unit="query batch",
        ):
            end = min(start + self.chunk_size, len(queries))
            similarities = query_embeddings[start:end] @ self.item_embeddings.T
            top_scores, top_indices = torch.topk(similarities, k=top_k, dim=1)
            top_indices = top_indices.cpu().tolist()
            top_scores = top_scores.float().cpu().tolist()

            for offset, (indices, scores) in enumerate(zip(top_indices, top_scores)):
                query_id = queries[start + offset]["query_id"]
                predictions[query_id] = [self.ids[index] for index in indices]
                scores_by_query[query_id] = scores

        if return_scores:
            return predictions, scores_by_query
        return predictions


def run_biencoder_experiment(
    catalog,
    catalog_ids,
    validation_queries,
    qrels,
    model_name,
    model_key=None,
    top_k=TOP_K,
    max_seq_length=256,
    batch_size=EMBEDDING_BATCH_SIZE,
    chunk_size=RETRIEVAL_CHUNK_SIZE,
):
    """Run and persist one zero-shot full-catalog Bi-Encoder validation experiment."""
    model_key = model_key or model_name.split("/")[-1]
    config = {
        "experiment_id": "BIENCODER",
        "name": f"zero_shot_{model_key}",
        "architecture": "biencoder",
        "training_method": "none",
        "candidate_generation": "full_catalog",
        "model_name": model_name,
        "max_seq_length": max_seq_length,
        "embedding_batch_size": batch_size,
        "retrieval_chunk_size": chunk_size,
        "top_k": top_k,
        "evaluation_split": "validation",
        "num_catalog_items": len(catalog),
        "num_validation_queries": len(validation_queries),
    }

    with ExperimentRun(config) as run:
        run.logger.info("Loading model and encoding full catalog: %s", model_name)
        build_start = time.perf_counter()
        retriever = BiEncoderRetriever(
            catalog=catalog,
            catalog_ids=catalog_ids,
            model_name=model_name,
            max_seq_length=max_seq_length,
            batch_size=batch_size,
            chunk_size=chunk_size,
        )
        index_build_time = time.perf_counter() - build_start

        run.logger.info("Retrieving validation queries against the full catalog")
        retrieval_start = time.perf_counter()
        predictions, scores = retriever.retrieve(
            validation_queries, top_k=top_k, return_scores=True
        )
        retrieval_time = time.perf_counter() - retrieval_start

        metrics = evaluate_recall(predictions, qrels, k=top_k)
        metrics.update({
            "index_build_time_sec": round(index_build_time, 3),
            "inference_time_sec": round(retrieval_time, 3),
            "inference_time_per_query_sec": round(
                retrieval_time / max(len(validation_queries), 1), 6
            ),
        })
        run.log_metrics(metrics)
        run.save_predictions(predictions, scores)
        run.logger.info("Bi-Encoder experiment complete: %s", metrics)

        del retriever

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics
