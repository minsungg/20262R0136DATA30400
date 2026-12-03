"""Frozen-encoder, ColBERT-style late-interaction retrieval.

This is a zero-shot token-level MaxSim baseline. The Transformer is never
fine-tuned and no trainable projection is used. Item token embeddings are
cached locally in SQLite; query token embeddings are computed on demand.
"""
import hashlib
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from tqdm.auto import tqdm

from .config import DEVICE, TOP_K, EMBEDDING_BATCH_SIZE
from .evaluation import evaluate_recall
from .experiment.runner import ExperimentRun
from .text_utils import get_item_text, get_query_reviews


class LateInteractionRetriever:
    """BM25 candidate reranker using frozen token embeddings and MaxSim."""

    def __init__(
        self,
        model_name,
        max_seq_length=128,
        batch_size=64,
        query_batch_size=32,
        aggregation_top_n=1,
        cache_dir="cache/late_interaction",
        use_cache=True,
    ):
        if not 1 <= aggregation_top_n <= 5:
            raise ValueError("aggregation_top_n must be between 1 and 5")
        self.device = DEVICE
        self.model_name = model_name
        self.max_seq_length = int(max_seq_length)
        self.batch_size = int(batch_size)
        self.query_batch_size = int(query_batch_size)
        self.aggregation_top_n = int(aggregation_top_n)
        self.use_cache = bool(use_cache)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name).to(self.device)
        self.encoder.eval()
        self.encoder.requires_grad_(False)
        self.hidden_size = int(self.encoder.config.hidden_size)

        digest = hashlib.sha256()
        digest.update(model_name.encode("utf-8"))
        digest.update(str(self.max_seq_length).encode("utf-8"))
        digest.update(b"frozen_token_embeddings_mean_maxsim_v1")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / f"{digest.hexdigest()[:24]}.sqlite"
        self.connection = None
        if self.use_cache:
            self.connection = sqlite3.connect(str(self.db_path))
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS item_embeddings (
                    text_hash TEXT PRIMARY KEY,
                    token_count INTEGER NOT NULL,
                    hidden_size INTEGER NOT NULL,
                    embedding BLOB NOT NULL
                )
                """
            )
            self.connection.commit()

    @staticmethod
    def _hash_text(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @torch.no_grad()
    def _encode_token_batches(self, texts, desc=None):
        """Return one normalized [tokens, hidden] tensor per input text."""
        outputs = []
        iterator = range(0, len(texts), self.batch_size)
        if desc is not None:
            iterator = tqdm(iterator, desc=desc, unit="batch")
        for start in iterator:
            batch = texts[start : start + self.batch_size]
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
                return_special_tokens_mask=True,
            )
            special_mask = tokens.pop("special_tokens_mask").to(self.device).bool()
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            output = self.encoder(**tokens).last_hidden_state
            keep = tokens["attention_mask"].bool() & ~special_mask
            for row in range(output.shape[0]):
                vector = output[row][keep[row]]
                # Defensive fallback for unusual tokenizers that mark every
                # position as special.
                if vector.shape[0] == 0:
                    vector = output[row][tokens["attention_mask"][row].bool()]
                vector = torch.nn.functional.normalize(vector.float(), p=2, dim=-1)
                outputs.append(vector)
        return outputs

    @torch.no_grad()
    def _get_item_embeddings(self, texts, progress_desc=None):
        """Load item token vectors from SQLite and encode only cache misses.

        progress_desc is used only by the explicit cache-preparation notebook
        cell. Retrieval leaves it unset to avoid nested progress bars.
        """

        if not texts:
            return []
        if not self.use_cache:
            return self._encode_token_batches(texts, desc="Late Interaction item encoding")

        hashes = [self._hash_text(text) for text in texts]
        found = {}
        for text_hash in set(hashes):
            row = self.connection.execute(
                "SELECT token_count, hidden_size, embedding FROM item_embeddings WHERE text_hash = ?",
                (text_hash,),
            ).fetchone()
            if row is not None:
                token_count, hidden_size, blob = row
                array = np.frombuffer(blob, dtype=np.float16).reshape(
                    token_count, hidden_size
                ).copy()
                found[text_hash] = torch.from_numpy(array).to(
                    self.device, dtype=torch.float32
                )

        missing_by_hash = {}
        for text, text_hash in zip(texts, hashes):
            if text_hash not in found:
                missing_by_hash.setdefault(text_hash, text)
        missing = list(missing_by_hash.items())

        # Show progress only during the dedicated, one-time cache preparation.
        # Normal retrieval is already covered by its outer query-batch bar.
        starts = range(0, len(missing), self.batch_size)
        if progress_desc is not None and missing:
            starts = tqdm(starts, total=(len(missing) + self.batch_size - 1) // self.batch_size,
                          desc=progress_desc, unit="batch")
        for start in starts:
            batch = missing[start : start + self.batch_size]
            vectors = self._encode_token_batches(
                [text for _, text in batch], desc=None
            )
            for (text_hash, _), vector in zip(batch, vectors):
                cpu_array = vector.detach().cpu().numpy().astype(np.float16)
                self.connection.execute(
                    """
                    INSERT OR REPLACE INTO item_embeddings
                    (text_hash, token_count, hidden_size, embedding)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        text_hash,
                        int(cpu_array.shape[0]),
                        int(cpu_array.shape[1]),
                        sqlite3.Binary(cpu_array.tobytes()),
                    ),
                )
                found[text_hash] = vector
            self.connection.commit()

        return [found[text_hash] for text_hash in hashes]

    @torch.no_grad()
    def prepare_item_cache(self, item_texts, desc="Late Interaction catalog embeddings"):
        """Precompute and persist token embeddings for the supplied catalog texts."""
        if not self.use_cache:
            raise RuntimeError("prepare_item_cache requires use_cache=True")
        item_texts = list(item_texts)
        if not item_texts:
            return 0
        before = self.connection.execute(
            "SELECT COUNT(*) FROM item_embeddings"
        ).fetchone()[0]

        # Process bounded chunks. Returning all catalog token tensors at once
        # would retain tens of thousands of vectors on the GPU unnecessarily.
        for start in tqdm(
            range(0, len(item_texts), self.batch_size),
            desc=desc,
            unit="batch",
        ):
            self._get_item_embeddings(
                item_texts[start : start + self.batch_size]
            )

        after = self.connection.execute(
            "SELECT COUNT(*) FROM item_embeddings"
        ).fetchone()[0]
        return max(after - before, 0)

    @staticmethod
    def _mean_maxsim(query_tokens, item_tokens):
        """Mean over query-token MaxSim scores, reducing review-length bias."""
        similarities = query_tokens @ item_tokens.T
        return similarities.max(dim=1).values.mean()

    @torch.no_grad()
    def retrieve(
        self,
        queries,
        candidate_ids_by_query,
        item_lookup,
        top_k=TOP_K,
        desc="Late Interaction reranking",
    ):
        """Rerank supplied candidate IDs; never performs full-catalog token matching."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        predictions, score_map = {}, {}
        for start in tqdm(
            range(0, len(queries), self.query_batch_size),
            desc=desc,
            unit="query batch",
        ):
            query_batch = queries[start : start + self.query_batch_size]
            candidate_groups = [
                candidate_ids_by_query.get(query["query_id"], [])
                for query in query_batch
            ]
            flat_reviews = [
                review for query in query_batch for review in get_query_reviews(query)
            ]
            query_vectors = self._encode_token_batches(flat_reviews, desc=None)
            query_groups = [
                query_vectors[i * 5 : (i + 1) * 5]
                for i in range(len(query_batch))
            ]

            unique_ids = list(dict.fromkeys(
                item_id for group in candidate_groups for item_id in group
            ))
            unique_texts = []
            id_to_text = {}
            for item_id in unique_ids:
                if item_id not in item_lookup:
                    raise KeyError(f"Candidate item ID is missing from item_lookup: {item_id}")
                text = item_lookup[item_id]
                id_to_text[item_id] = text
                unique_texts.append(text)
            unique_vectors = self._get_item_embeddings(unique_texts)
            text_to_vector = {}
            for text, vector in zip(unique_texts, unique_vectors):
                text_to_vector[text] = vector

            for query, review_vectors, candidate_ids in zip(
                query_batch, query_groups, candidate_groups
            ):
                item_review_scores = []
                for item_id in candidate_ids:
                    item_vector = text_to_vector[id_to_text[item_id]]
                    review_scores = torch.stack([
                        self._mean_maxsim(review_vector, item_vector)
                        for review_vector in review_vectors
                    ])
                    item_review_scores.append(review_scores)
                if not item_review_scores:
                    predictions[query["query_id"]] = []
                    score_map[query["query_id"]] = []
                    continue
                matrix = torch.stack(item_review_scores, dim=0)
                n = min(self.aggregation_top_n, matrix.shape[1])
                scores = torch.topk(matrix, k=n, dim=1).values.mean(dim=1)
                order = torch.argsort(scores, descending=True)[:top_k]
                predictions[query["query_id"]] = [
                    candidate_ids[index] for index in order.cpu().tolist()
                ]
                score_map[query["query_id"]] = [
                    float(scores[index].cpu()) for index in order.cpu().tolist()
                ]
        return predictions, score_map

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None


def run_late_interaction_experiment(
    catalog,
    catalog_ids,
    validation_queries,
    qrels,
    bm25_retriever,
    model_name,
    candidate_k=50,
    top_k=TOP_K,
    max_seq_length=128,
    batch_size=64,
    query_batch_size=32,
    aggregation_top_n=1,
    cache_dir="cache/late_interaction",
):
    """Evaluate frozen token-level MaxSim over BM25 Top-K candidates."""
    config = {
        "experiment_id": "LATE_INTERACTION",
        "name": "frozen_minilm_bm25_maxsim",
        "architecture": "late_interaction",
        "training_method": "none",
        "encoder_fine_tuning": False,
        "candidate_generation": "BM25",
        "candidate_k": candidate_k,
        "scoring": "mean_query_token_maxsim",
        "query_review_aggregation": "top_n_mean",
        "aggregation_top_n": aggregation_top_n,
        "model_name": model_name,
        "max_seq_length": max_seq_length,
        "embedding_batch_size": batch_size,
        "query_batch_size": query_batch_size,
        "top_k": top_k,
        "evaluation_split": "validation",
        "num_catalog_items": len(catalog),
        "num_validation_queries": len(validation_queries),
    }
    with ExperimentRun(config) as run:
        candidate_start = time.perf_counter()
        candidates = bm25_retriever.retrieve(validation_queries, top_k=candidate_k)
        candidate_time = time.perf_counter() - candidate_start
        candidate_recall = evaluate_recall(candidates, qrels, k=candidate_k)

        item_lookup = {
            item["item_id"]: get_item_text(item) for item in catalog
        }
        retriever = LateInteractionRetriever(
            model_name=model_name,
            max_seq_length=max_seq_length,
            batch_size=batch_size,
            query_batch_size=query_batch_size,
            aggregation_top_n=aggregation_top_n,
            cache_dir=cache_dir,
        )
        try:
            inference_start = time.perf_counter()
            predictions, scores = retriever.retrieve(
                validation_queries, candidates, item_lookup, top_k=top_k
            )
            inference_time = time.perf_counter() - inference_start
            metrics = evaluate_recall(predictions, qrels, k=top_k)
            metrics.update({
                "candidate_recall": candidate_recall[f"Recall@{candidate_k}"],
                "candidate_retrieval_time_sec": round(candidate_time, 3),
                "reranking_time_sec": round(inference_time, 3),
                "reranking_time_per_query_sec": round(
                    inference_time / max(len(validation_queries), 1), 6
                ),
            })
            run.log_metrics(metrics)
            run.save_predictions(predictions, scores)
            run.logger.info("Late Interaction experiment complete: %s", metrics)
        finally:
            retriever.close()
    return predictions, metrics
