"""Independent BM25 + dense hybrid retrieval followed by a pretrained Cross-Encoder.

This module is deliberately separate from the existing zero-shot/LTR Bi-Encoder paths.
Dense item vectors are cached locally; no fine-tuning or ANN index is used.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

from .config import DEVICE
from .evaluation import evaluate_recall
from .text_utils import get_item_text, get_query_reviews


DENSE_MODELS = {
    "contriever_msmarco": {
        "name": "facebook/contriever-msmarco",
        "pooling": "mean",
        "normalize": True,
    },
    "msmarco_minilm_l12_cos_v5": {
        "name": "sentence-transformers/msmarco-MiniLM-L12-cos-v5",
        "pooling": "mean",
        "normalize": True,
    },
}
DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L6-v2"


def _query_text(query):
    # Keep all five reviews, with explicit boundaries, as one CE query.
    return " [SEP] ".join(get_query_reviews(query))


class DenseCatalogRetriever:
    """Full-catalog dense retrieval with persistent FP16 catalog embeddings."""

    def __init__(self, catalog, catalog_ids, model_key, max_length=256,
                 batch_size=64, aggregation_top_n=1,
                 cache_dir="cache/hybrid_dense"):
        if model_key not in DENSE_MODELS:
            raise ValueError(f"Unknown dense model key: {model_key}")
        cfg = DENSE_MODELS[model_key]
        self.model_key = model_key
        self.model_name = cfg["name"]
        self.pooling = cfg["pooling"]
        self.normalize = cfg["normalize"]
        self.ids = list(catalog_ids)
        if len(catalog) != len(self.ids) or len(set(self.ids)) != len(self.ids):
            raise ValueError("catalog/catalog_ids must have matching lengths and unique IDs")
        self.device = DEVICE
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        if not 1 <= aggregation_top_n <= 5:
            raise ValueError(
                f"aggregation_top_n must be between 1 and 5, got {aggregation_top_n}"
            )
        self.aggregation_top_n = int(aggregation_top_n)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.encoder = AutoModel.from_pretrained(self.model_name).to(self.device).eval()
        self.item_texts = [get_item_text(item) for item in catalog]
        digest = hashlib.sha256()
        digest.update(json.dumps({
            "model": self.model_name, "pooling": self.pooling,
            "normalize": self.normalize, "max_length": self.max_length,
            "ids": [str(x) for x in self.ids],
        }, sort_keys=True).encode())
        for value in self.item_texts:
            digest.update(value.encode("utf-8")); digest.update(b"\0")
        self.fingerprint = digest.hexdigest()
        self.cache_dir = Path(cache_dir)
        self.cache_path = self.cache_dir / f"{model_key}_{self.fingerprint[:20]}.npy"
        self.metadata_path = self.cache_path.with_suffix(".json")
        self.cache_info = {"cache_hit": False, "cache_load_time_sec": 0.0,
                           "encoding_time_sec": 0.0}
        self.item_embeddings = self._load_or_build()

    @torch.no_grad()
    def _encode(self, texts, desc=None):
        chunks = []
        for start in tqdm(range(0, len(texts), self.batch_size), desc=desc,
                          unit="batch", leave=False):
            batch = self.tokenizer(
                texts[start:start+self.batch_size], padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt"
            )
            batch = {k: v.to(self.device) for k, v in batch.items()}
            hidden = self.encoder(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vectors = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)
            if self.normalize:
                vectors = torch.nn.functional.normalize(vectors, p=2, dim=-1)
            chunks.append(vectors)
        if not chunks:
            return torch.empty((0, self.encoder.config.hidden_size), device=self.device)
        return torch.cat(chunks, dim=0)

    def _load_or_build(self):
        if self.cache_path.exists() and self.metadata_path.exists():
            start = time.perf_counter()
            try:
                meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                arr = np.load(self.cache_path, mmap_mode="r")
                if (meta.get("fingerprint") == self.fingerprint
                    and arr.ndim == 2 and arr.shape[0] == len(self.ids)):
                    self.cache_info["cache_hit"] = True
                    self.cache_info["cache_load_time_sec"] = time.perf_counter()-start
                    print(f"Loaded dense item cache: {self.cache_path}")
                    return torch.from_numpy(np.array(arr, dtype=np.float32, copy=True)).to(self.device)
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        print(f"Encoding {len(self.item_texts):,} catalog items with {self.model_name}")
        start = time.perf_counter()
        vectors = self._encode(self.item_texts, desc=f"{self.model_key} catalog")
        self.cache_info["encoding_time_sec"] = time.perf_counter()-start
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temp = self.cache_path.with_name(self.cache_path.stem+".tmp.npy")
        np.save(temp, vectors.detach().cpu().numpy().astype(np.float16))
        temp.replace(self.cache_path)
        self.metadata_path.write_text(json.dumps({
            "fingerprint": self.fingerprint, "model_name": self.model_name,
            "pooling": self.pooling, "normalize": self.normalize,
            "max_length": self.max_length, "num_items": len(self.ids),
            "dtype": "float16",
        }, indent=2), encoding="utf-8")
        print(f"Saved dense item cache: {self.cache_path}")
        return vectors

    @torch.no_grad()
    def retrieve(self, queries, top_k=500, chunk_size=8):
        """Search the full catalog using five independent review embeddings.

        For each product, aggregate the top-N similarities across its five
        review-level query vectors, matching BiEncoderRetriever semantics.
        """
        if top_k < 1 or top_k > len(self.ids):
            raise ValueError(
                f"top_k must be between 1 and {len(self.ids)}, got {top_k}"
            )
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")

        predictions, scores_out = {}, {}
        for start in tqdm(
            range(0, len(queries), chunk_size),
            desc=f"Full-catalog dense retrieval ({self.model_key})",
            unit="query batch",
            leave=False,
        ):
            batch_queries = queries[start:start + chunk_size]
            review_texts = [
                review
                for query in batch_queries
                for review in get_query_reviews(query)
            ]
            review_embeddings = self._encode(
                review_texts, desc="Query review encoding"
            ).view(len(batch_queries), 5, -1)

            # [query, review, catalog_item]
            review_similarities = torch.einsum(
                "qrd,nd->qrn", review_embeddings, self.item_embeddings
            )
            aggregated_scores = torch.topk(
                review_similarities,
                k=self.aggregation_top_n,
                dim=1,
            ).values.mean(dim=1)
            values, indices = torch.topk(
                aggregated_scores, k=top_k, dim=1
            )

            for offset, (idx, val) in enumerate(zip(
                indices.cpu().tolist(), values.float().cpu().tolist()
            )):
                qid = batch_queries[offset]["query_id"]
                predictions[qid] = [self.ids[i] for i in idx]
                scores_out[qid] = [float(x) for x in val]
        return predictions, scores_out


def weighted_reciprocal_rank_fusion(bm25_ranked, dense_ranked, alpha=0.2, top_k=50):
    """Weighted reciprocal-rank fusion; absent rank contributes zero."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    output, score_output = {}, {}
    query_ids = set(bm25_ranked) | set(dense_ranked)
    for qid in query_ids:
        scores = {}
        for rank, item_id in enumerate(bm25_ranked.get(qid, []), start=1):
            scores[item_id] = scores.get(item_id, 0.0) + alpha / rank
        for rank, item_id in enumerate(dense_ranked.get(qid, []), start=1):
            scores[item_id] = scores.get(item_id, 0.0) + (1.0-alpha) / rank
        ranked = sorted(scores.items(), key=lambda x: (-x[1], str(x[0])))[:top_k]
        output[qid] = [item for item, _ in ranked]
        score_output[qid] = [float(score) for _, score in ranked]
    return output, score_output


class PretrainedCrossEncoder:
    """Use the checkpoint's original sequence-classification/ranking head."""

    def __init__(self, model_name=DEFAULT_CROSS_ENCODER, max_length=512,
                 batch_size=32):
        self.model_name = model_name
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(DEVICE).eval()
        self.length_diagnostics = None

    @torch.no_grad()
    def rerank(self, queries, candidate_map, catalog_by_id, top_k=10):
        predictions, score_map = {}, {}
        for query in tqdm(queries, desc="Cross-Encoder reranking", leave=False):
            qid = query["query_id"]
            candidates = candidate_map.get(qid, [])
            if not candidates:
                predictions[qid], score_map[qid] = [], []
                continue
            qtext = _query_text(query)
            pairs = [(qtext, get_item_text(catalog_by_id[item_id]))
                     for item_id in candidates if item_id in catalog_by_id]
            valid_ids = [item_id for item_id in candidates if item_id in catalog_by_id]
            if self.length_diagnostics is None and pairs:
                sample_pairs = pairs[:min(100, len(pairs))]
                raw = self.tokenizer(
                    [x[0] for x in sample_pairs], [x[1] for x in sample_pairs],
                    truncation=False, padding=False,
                )
                lengths = [len(ids) for ids in raw["input_ids"]]
                self.length_diagnostics = {
                    "sampled_pairs": len(lengths),
                    "max_untruncated_tokens": max(lengths),
                    "mean_untruncated_tokens": round(float(np.mean(lengths)), 1),
                    "pairs_over_max_length": sum(n > self.max_length for n in lengths),
                    "max_length": self.max_length,
                    "truncation_side": self.tokenizer.truncation_side,
                }
                print("Cross-Encoder input-length check:", self.length_diagnostics)
            logits_all = []
            for start in range(0, len(pairs), self.batch_size):
                batch_pairs = pairs[start:start+self.batch_size]
                encoded = self.tokenizer(
                    [x[0] for x in batch_pairs], [x[1] for x in batch_pairs],
                    padding=True, truncation=True, max_length=self.max_length,
                    return_tensors="pt"
                )
                encoded = {k: v.to(DEVICE) for k, v in encoded.items()}
                logits = self.model(**encoded).logits
                if logits.ndim == 2 and logits.shape[-1] > 1:
                    logits = logits[:, -1]
                logits_all.extend(logits.reshape(-1).float().cpu().tolist())
            ranked = sorted(zip(valid_ids, logits_all),
                            key=lambda x: x[1], reverse=True)[:top_k]
            predictions[qid] = [item for item, _ in ranked]
            score_map[qid] = [float(score) for _, score in ranked]
        return predictions, score_map


def run_hybrid_crossencoder_experiment(
    catalog, catalog_ids, queries, qrels, bm25_retriever, dense_model_key,
    bm25_k=500, dense_k=500, hybrid_k=50, alpha=0.2, final_k=10,
    dense_max_length=256, dense_batch_size=64, dense_chunk_size=8,
    dense_aggregation_top_n=1,
    cross_encoder_name=DEFAULT_CROSS_ENCODER, cross_encoder_max_length=512,
    cross_encoder_batch_size=32, cache_dir="cache/hybrid_dense",
):
    """Run and evaluate BM25, dense, hybrid candidates, and CE reranking."""
    catalog_by_id = {item["item_id"]: item for item in catalog}
    timings = {}
    t0 = time.perf_counter()
    bm25_candidates, _ = bm25_retriever.retrieve_with_scores(queries, top_k=bm25_k)
    timings["bm25_retrieval_sec"] = time.perf_counter()-t0

    t0 = time.perf_counter()
    dense = DenseCatalogRetriever(
        catalog, catalog_ids, dense_model_key, max_length=dense_max_length,
        batch_size=dense_batch_size,
        aggregation_top_n=dense_aggregation_top_n,
        cache_dir=cache_dir,
    )
    timings["dense_model_and_cache_prepare_sec"] = time.perf_counter()-t0
    cache_info = dict(dense.cache_info)
    t0 = time.perf_counter()
    dense_candidates, _ = dense.retrieve(queries, top_k=dense_k, chunk_size=dense_chunk_size)
    timings["dense_cached_query_search_sec"] = time.perf_counter()-t0
    timings["dense_cache_encoding_sec"] = cache_info["encoding_time_sec"]
    timings["dense_cache_load_sec"] = cache_info["cache_load_time_sec"]
    t0 = time.perf_counter()
    bm25_top_hybrid_budget = {qid: items[:hybrid_k] for qid, items in bm25_candidates.items()}
    hybrid_candidates, hybrid_scores = weighted_reciprocal_rank_fusion(
        bm25_candidates, dense_candidates, alpha=alpha, top_k=hybrid_k
    )
    timings["fusion_sec"] = time.perf_counter()-t0

    t0 = time.perf_counter()
    cross_encoder = PretrainedCrossEncoder(
        cross_encoder_name, max_length=cross_encoder_max_length,
        batch_size=cross_encoder_batch_size,
    )
    bm25_ce, _ = cross_encoder.rerank(queries, bm25_top_hybrid_budget, catalog_by_id, top_k=final_k)
    timings["cross_encoder_bm25_sec"] = time.perf_counter()-t0
    t0 = time.perf_counter()
    hybrid_ce, _ = cross_encoder.rerank(queries, hybrid_candidates, catalog_by_id, top_k=final_k)
    timings["cross_encoder_hybrid_sec"] = time.perf_counter()-t0

    metrics = {
        "BM25": {
            **evaluate_recall(bm25_candidates, qrels, k=10, show_progress=False),
            **{f"Recall@{hybrid_k}": evaluate_recall(bm25_candidates, qrels, k=hybrid_k, show_progress=False)[f"Recall@{hybrid_k}"]},
        },
        "Dense": {
            **evaluate_recall(dense_candidates, qrels, k=10, show_progress=False),
            **{f"Recall@{hybrid_k}": evaluate_recall(dense_candidates, qrels, k=hybrid_k, show_progress=False)[f"Recall@{hybrid_k}"]},
        },
        "Hybrid": {
            **evaluate_recall(hybrid_candidates, qrels, k=10, show_progress=False),
            **{f"Recall@{hybrid_k}": evaluate_recall(hybrid_candidates, qrels, k=hybrid_k, show_progress=False)[f"Recall@{hybrid_k}"]},
        },
        "BM25_CrossEncoder": evaluate_recall(bm25_ce, qrels, k=final_k, show_progress=False),
        "Hybrid_CrossEncoder": evaluate_recall(hybrid_ce, qrels, k=final_k, show_progress=False),
    }
    gold = {qid: set(items) for qid, items in qrels.items()}
    bm25_hit = {qid for qid, items in bm25_top_hybrid_budget.items() if gold.get(qid, set()) & set(items)}
    hybrid_hit = {qid for qid, items in hybrid_candidates.items() if gold.get(qid, set()) & set(items)}
    bm25_ce_hit = {qid for qid, items in bm25_ce.items() if gold.get(qid, set()) & set(items)}
    hybrid_ce_hit = {qid for qid, items in hybrid_ce.items() if gold.get(qid, set()) & set(items)}
    bm25_pre_top10_hit = {qid for qid, items in bm25_top_hybrid_budget.items() if gold.get(qid, set()) & set(items[:final_k])}
    hybrid_pre_top10_hit = {qid for qid, items in hybrid_candidates.items() if gold.get(qid, set()) & set(items[:final_k])}
    metrics["candidate_changes"] = {
        "hybrid_new_gold_queries_vs_bm25": len(hybrid_hit-bm25_hit),
        "hybrid_lost_gold_queries_vs_bm25": len(bm25_hit-hybrid_hit),
        "bm25_ce_top10_gold_queries": len(bm25_ce_hit),
        "hybrid_ce_top10_gold_queries": len(hybrid_ce_hit),
        "bm25_ce_top10_new_gold_queries": len(bm25_ce_hit-bm25_pre_top10_hit),
        "bm25_ce_top10_lost_gold_queries": len(bm25_pre_top10_hit-bm25_ce_hit),
        "hybrid_ce_top10_new_gold_queries": len(hybrid_ce_hit-hybrid_pre_top10_hit),
        "hybrid_ce_top10_lost_gold_queries": len(hybrid_pre_top10_hit-hybrid_ce_hit),
        "bm25_top50_gold_queries": len(bm25_hit),
        "hybrid_top50_gold_queries": len(hybrid_hit),
    }
    metrics["cross_encoder_input_length_diagnostics"] = cross_encoder.length_diagnostics
    metrics["timings_sec"] = timings
    metrics["settings"] = {
        "dense_model_key": dense_model_key, "dense_model": DENSE_MODELS[dense_model_key]["name"],
        "cross_encoder": cross_encoder_name, "bm25_k": bm25_k, "dense_k": dense_k,
        "hybrid_k": hybrid_k, "alpha_bm25": alpha, "final_k": final_k,
        "dense_pooling": DENSE_MODELS[dense_model_key]["pooling"],
        "dense_normalize": DENSE_MODELS[dense_model_key]["normalize"],
        "dense_aggregation_top_n": dense_aggregation_top_n,
        "dense_query_representation": "five_independent_reviews_top_n_mean_similarity",
    }
    return {
        "metrics": metrics, "bm25_candidates": bm25_candidates,
        "dense_candidates": dense_candidates, "hybrid_candidates": hybrid_candidates,
        "bm25_crossencoder": bm25_ce, "hybrid_crossencoder": hybrid_ce,
        "dense_retriever": dense,
    }
