"""Standalone pretrained Bi-Encoder retrieval with persistent catalog embedding cache."""
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

from .config import DEVICE, EMBEDDING_BATCH_SIZE, RETRIEVAL_CHUNK_SIZE, TOP_K
from .evaluation import evaluate_recall
from .experiment.runner import ExperimentRun
from .text_utils import get_item_text, get_query_reviews


DEFAULT_BIENCODER_MODELS = {
    "msmarco_minilm_l6_cos_v5":
        "sentence-transformers/msmarco-MiniLM-L6-cos-v5",
    "contriever_msmarco": "facebook/contriever-msmarco",
}

DEFAULT_BIENCODER_POOLING = {
    "msmarco_minilm_l6_cos_v5": "cls",
    "contriever_msmarco": "mean",
}


class BiEncoderRetriever:
    """Encode queries independently and retrieve against cached catalog embeddings."""

    def __init__(
        self,
        catalog,
        catalog_ids,
        model_name,
        max_seq_length=256,
        batch_size=EMBEDDING_BATCH_SIZE,
        chunk_size=RETRIEVAL_CHUNK_SIZE,
        aggregation_top_n=1,
        pooling="cls",
        use_cache=True,
        cache_dir="cache/biencoder",
    ):
        if len(catalog) != len(catalog_ids):
            raise ValueError("catalog and catalog_ids must have equal lengths")
        if len(set(catalog_ids)) != len(catalog_ids):
            raise ValueError("catalog_ids must be unique")

        self.device = str(DEVICE)
        self.ids = list(catalog_ids)
        self.batch_size = batch_size
        self.chunk_size = chunk_size
        if not 1 <= aggregation_top_n <= 5:
            raise ValueError(
                f"aggregation_top_n must be between 1 and 5, got {aggregation_top_n}"
            )
        self.aggregation_top_n = aggregation_top_n
        if pooling not in ("cls", "mean"):
            raise ValueError(f"pooling must be 'cls' or 'mean', got {pooling}")
        self.pooling = pooling
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.use_cache = use_cache

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name).to(self.device)
        self.encoder.eval()

        item_texts = [get_item_text(item) for item in catalog]
        fingerprint = self._make_fingerprint(item_texts)

        self.cache_dir = Path(cache_dir)
        safe_model_name = model_name.split("/")[-1].replace("/", "_")
        self.cache_path = (
            self.cache_dir / f"{safe_model_name}_{fingerprint[:16]}.npy"
        )
        self.metadata_path = self.cache_path.with_suffix(".json")

        self.cache_info = {
            "cache_enabled": use_cache,
            "cache_hit": False,
            "cache_path": str(self.cache_path),
            "cache_load_time_sec": 0.0,
            "catalog_encoding_time_sec": 0.0,
        }

        if use_cache and self._load_cache(len(item_texts), fingerprint):
            self.cache_info["cache_hit"] = True
            print(f"Loaded catalog embeddings from cache: {self.cache_path}")
        else:
            print("Building catalog embeddings...")
            start = time.perf_counter()

            self.item_embeddings = self._encode_texts(
                item_texts, show_progress=True, desc="Catalog CLS encoding"
            )

            self.cache_info["catalog_encoding_time_sec"] = (
                time.perf_counter() - start
            )

            if use_cache:
                self._save_cache(fingerprint)

    @torch.no_grad()
    def _encode_texts(self, texts, show_progress=False, desc=None):
        """Encode text using the configured CLS or attention-mask mean pooling."""
        desc = desc or f"{self.pooling.upper()} encoding"
        chunks = []
        iterator = range(0, len(texts), self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc=desc, unit="batch", leave=False)
        for start in iterator:
            batch = texts[start:start + self.batch_size]
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            )
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            hidden = self.encoder(**tokens).last_hidden_state
            if self.pooling == "cls":
                embeddings = hidden[:, 0, :]
            else:
                mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                embeddings = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)
            chunks.append(embeddings)
        if not chunks:
            return torch.empty((0, self.encoder.config.hidden_size), device=self.device)
        return torch.cat(chunks, dim=0)

    @property
    def cache_hit(self):
        """Whether catalog embeddings were loaded from an existing cache."""
        return self.cache_info["cache_hit"]

    @property
    def cache_load_time_sec(self):
        """Time spent loading catalog embeddings from disk."""
        return self.cache_info["cache_load_time_sec"]

    @property
    def catalog_encoding_time_sec(self):
        """Time spent encoding catalog items when building the cache."""
        return self.cache_info["catalog_encoding_time_sec"]

    def _make_fingerprint(self, item_texts):
        """Fingerprint model settings, item IDs, and exact item text."""
        digest = hashlib.sha256()

        settings = {
            "model_name": self.model_name,
            "max_seq_length": self.max_seq_length,
            "num_items": len(item_texts),
            "catalog_ids": [str(item_id) for item_id in self.ids],
            "normalization": "l2",
            "pooling": self.pooling,
            "embedding_version": f"{self.pooling}_only_v2",
            "text_builder": "get_item_text_v1",
        }
        digest.update(json.dumps(settings, sort_keys=True).encode("utf-8"))

        for item_text in item_texts:
            digest.update(item_text.encode("utf-8"))
            digest.update(b"\0")

        return digest.hexdigest()

    def _load_cache(self, expected_size, fingerprint):
        """Load a matching cache; reject incomplete or incompatible files."""
        if not self.cache_path.is_file() or not self.metadata_path.is_file():
            return False

        start = time.perf_counter()

        try:
            with self.metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)

            if metadata.get("fingerprint") != fingerprint:
                return False
            if metadata.get("model_name") != self.model_name:
                return False
            if metadata.get("max_seq_length") != self.max_seq_length:
                return False
            if metadata.get("num_items") != expected_size:
                return False
            if metadata.get("normalization") != "l2":
                return False
            if metadata.get("pooling") != self.pooling:
                return False
            if metadata.get("embedding_version") != f"{self.pooling}_only_v2":
                return False

            embeddings = np.load(self.cache_path, mmap_mode="r")
            if embeddings.ndim != 2 or embeddings.shape[0] != expected_size:
                return False
            if metadata.get("embedding_dim") != embeddings.shape[1]:
                return False

            # Disk storage uses FP16; retrieval uses FP32 for stable similarity.
            self.item_embeddings = torch.from_numpy(
                np.array(embeddings, dtype=np.float32, copy=True)
            ).to(self.device)

            self.cache_info["cache_load_time_sec"] = (
                time.perf_counter() - start
            )
            return True

        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            print("Cache is invalid or unreadable; rebuilding it.")
            return False

    def _save_cache(self, fingerprint):
        """Persist normalized catalog vectors in compact FP16 format."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        embeddings = (
            self.item_embeddings.detach().cpu().numpy().astype(np.float16)
        )

        temp_cache = self.cache_path.with_name(
            self.cache_path.stem + ".tmp.npy"
        )
        temp_metadata = self.metadata_path.with_name(
            self.metadata_path.stem + ".tmp.json"
        )

        np.save(temp_cache, embeddings)

        metadata = {
            "fingerprint": fingerprint,
            "model_name": self.model_name,
            "max_seq_length": self.max_seq_length,
            "num_items": len(self.ids),
            "embedding_dim": int(embeddings.shape[1]),
            "dtype": "float16",
            "normalization": "l2",
            "pooling": self.pooling,
            "embedding_version": f"{self.pooling}_only_v2",
        }

        with temp_metadata.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)

        temp_cache.replace(self.cache_path)
        temp_metadata.replace(self.metadata_path)

        size_mib = self.cache_path.stat().st_size / (1024 ** 2)
        print(f"Saved catalog embeddings: {self.cache_path} ({size_mib:.1f} MiB)")

    @torch.no_grad()
    def retrieve(self, queries, top_k=TOP_K, return_scores=False):
        """Average each item's top-N similarities across the five reviews."""
        if top_k < 1 or top_k > len(self.ids):
            raise ValueError(f"top_k must be between 1 and {len(self.ids)}, got {top_k}")
        predictions, scores_by_query = {}, {}
        for start in tqdm(
            range(0, len(queries), self.chunk_size),
            desc="Full-catalog Bi-Encoder retrieval",
            unit="query batch",
            leave=False,
        ):
            batch = queries[start:start + self.chunk_size]
            review_texts = [
                review for query in batch for review in get_query_reviews(query)
            ]
            review_embeddings = self._encode_texts(review_texts).view(len(batch), 5, -1)
            review_similarities = torch.einsum(
                "qrd,nd->qrn", review_embeddings, self.item_embeddings
            )
            top_review_similarities = torch.topk(
                review_similarities, k=self.aggregation_top_n, dim=1
            ).values
            similarities = top_review_similarities.mean(dim=1)
            top_scores, top_indices = torch.topk(similarities, k=top_k, dim=1)
            for offset, (indices, scores) in enumerate(zip(
                top_indices.cpu().tolist(), top_scores.float().cpu().tolist()
            )):
                query_id = batch[offset]["query_id"]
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
    aggregation_top_n=1,
    pooling="cls",
    use_cache=True,
    cache_dir="cache/biencoder",
):
    """Run one zero-shot full-catalog Bi-Encoder validation experiment."""
    model_key = model_key or model_name.split("/")[-1]
    config = {
        "experiment_id": "BIENCODER",
        "name": f"zero_shot_{model_key}",
        "architecture": "biencoder",
        "training_method": "none",
        "candidate_generation": "full_catalog",
        "query_aggregation": "top_n_review_mean_similarity",
        "aggregation_top_n": aggregation_top_n,
        "model_name": model_name,
        "pooling": pooling,
        "max_seq_length": max_seq_length,
        "embedding_batch_size": batch_size,
        "retrieval_chunk_size": chunk_size,
        "top_k": top_k,
        "use_embedding_cache": use_cache,
        "cache_dir": str(cache_dir),
        "evaluation_split": "validation",
        "num_catalog_items": len(catalog),
        "num_validation_queries": len(validation_queries),
    }

    with ExperimentRun(config) as run:
        run.logger.info("Loading model: %s", model_name)
        build_start = time.perf_counter()

        retriever = BiEncoderRetriever(
            catalog=catalog,
            catalog_ids=catalog_ids,
            model_name=model_name,
            max_seq_length=max_seq_length,
            batch_size=batch_size,
            chunk_size=chunk_size,
            aggregation_top_n=aggregation_top_n,
            pooling=pooling,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )
        index_build_time = time.perf_counter() - build_start

        run.logger.info(
            "Catalog cache | hit=%s | load=%.3fs | encode=%.3fs",
            retriever.cache_info["cache_hit"],
            retriever.cache_info["cache_load_time_sec"],
            retriever.cache_info["catalog_encoding_time_sec"],
        )

        retrieval_start = time.perf_counter()
        predictions, scores = retriever.retrieve(
            validation_queries, top_k=top_k, return_scores=True
        )
        retrieval_time = time.perf_counter() - retrieval_start

        metrics = evaluate_recall(predictions, qrels, k=top_k)
        metrics.update({
            "index_build_time_sec": round(index_build_time, 3),
            "cache_hit": retriever.cache_info["cache_hit"],
            "cache_load_time_sec": round(
                retriever.cache_info["cache_load_time_sec"], 3
            ),
            "catalog_encoding_time_sec": round(
                retriever.cache_info["catalog_encoding_time_sec"], 3
            ),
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
