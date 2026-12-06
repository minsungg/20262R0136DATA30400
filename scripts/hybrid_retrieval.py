"""Full-catalog BM25 + Contriever retrieval, weighted RRF, and pretrained CE reranking.

The BM25 path is injected from the existing BM25Retriever and remains unchanged.
The dense branch mirrors the zero-shot BiEncoderRetriever representation.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification
from tqdm.auto import tqdm

from .config import DEVICE
from .evaluation import evaluate_recall
from .experiment.runner import ExperimentRun
from .text_utils import get_item_text, get_query_reviews

DEFAULT_DENSE_MODEL = "facebook/contriever-msmarco"
DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L6-v2"


def _ce_query(query):
    return " [SEP] ".join(get_query_reviews(query))


class ContrieverCatalogRetriever:
    """Exact full-catalog search; five reviews are encoded independently."""

    def __init__(self, catalog, catalog_ids, model_name=DEFAULT_DENSE_MODEL,
                 max_length=256, batch_size=64, aggregation_top_n=1,
                 cache_dir="cache/hybrid_dense"):
        if len(catalog) != len(catalog_ids) or len(set(catalog_ids)) != len(catalog_ids):
            raise ValueError("catalog and unique catalog_ids must have matching lengths")
        if not 1 <= aggregation_top_n <= 5:
            raise ValueError("aggregation_top_n must be between 1 and 5")
        self.ids = list(catalog_ids)
        self.model_name, self.max_length = model_name, int(max_length)
        self.batch_size, self.aggregation_top_n = int(batch_size), int(aggregation_top_n)
        self.device = DEVICE
        self.item_texts = [get_item_text(x) for x in catalog]
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name).to(DEVICE).eval()
        self.model_load_time_sec = time.perf_counter() - started

        settings = {
            "model": model_name, "max_length": self.max_length,
            "pooling": "attention_mask_mean", "normalization": "l2",
            "aggregation_top_n": self.aggregation_top_n,
            "catalog_ids": [str(x) for x in self.ids],
            "text_builder": "get_item_text_v1",
            "embedding_version": "contriever_mean_l2_independent_reviews_v1",
        }
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
        for text in self.item_texts:
            digest.update(text.encode("utf-8")); digest.update(b"\\0")
        self.fingerprint = digest.hexdigest()
        self.cache_dir = Path(cache_dir)
        safe_name = model_name.replace("/", "__")
        self.cache_path = self.cache_dir / f"{safe_name}_{self.fingerprint[:20]}.npy"
        self.meta_path = self.cache_path.with_suffix(".json")
        self.cache_info = {"cache_hit": False, "cache_path": str(self.cache_path),
                           "cache_load_time_sec": 0.0, "catalog_encoding_time_sec": 0.0}
        self.item_embeddings = self._load_or_build()

    @torch.no_grad()
    def _encode(self, texts, desc):
        chunks = []
        for start in tqdm(range(0, len(texts), self.batch_size), desc=desc,
                          unit="batch", leave=False):
            tokens = self.tokenizer(texts[start:start+self.batch_size],
                                    padding=True, truncation=True,
                                    max_length=self.max_length, return_tensors="pt")
            tokens = {k: v.to(DEVICE) for k, v in tokens.items()}
            hidden = self.encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vectors = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)
            chunks.append(torch.nn.functional.normalize(vectors, p=2, dim=-1))
        if not chunks:
            return torch.empty((0, self.encoder.config.hidden_size), device=DEVICE)
        return torch.cat(chunks)

    def _load_or_build(self):
        expected_ids = [str(x) for x in self.ids]
        if self.cache_path.is_file() and self.meta_path.is_file():
            start = time.perf_counter()
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                array = np.load(self.cache_path, mmap_mode="r")
                valid = (meta.get("fingerprint") == self.fingerprint
                         and meta.get("catalog_ids") == expected_ids
                         and meta.get("model_name") == self.model_name
                         and meta.get("max_length") == self.max_length
                         and meta.get("pooling") == "attention_mask_mean"
                         and meta.get("normalization") == "l2"
                         and array.ndim == 2 and array.shape[0] == len(self.ids))
                if valid:
                    self.cache_info["cache_hit"] = True
                    self.cache_info["cache_load_time_sec"] = time.perf_counter()-start
                    print("Loaded dense catalog cache:", self.cache_path)
                    return torch.from_numpy(np.array(array, dtype=np.float32, copy=True)).to(DEVICE)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                print("Dense cache is invalid; rebuilding.")
        started = time.perf_counter()
        vectors = self._encode(self.item_texts, "Contriever catalog encoding")
        self.cache_info["catalog_encoding_time_sec"] = time.perf_counter()-started
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temp = self.cache_path.with_name(self.cache_path.stem + ".tmp.npy")
        np.save(temp, vectors.cpu().numpy().astype(np.float16))
        temp.replace(self.cache_path)
        meta = {
            "fingerprint": self.fingerprint, "model_name": self.model_name,
            "max_length": self.max_length, "pooling": "attention_mask_mean",
            "normalization": "l2", "similarity": "inner_product",
            "aggregation_top_n": self.aggregation_top_n,
            "catalog_ids": expected_ids, "num_items": len(self.ids),
            "embedding_dim": int(vectors.shape[1]), "dtype": "float16",
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("Saved dense catalog cache:", self.cache_path)
        return vectors

    @torch.no_grad()
    def retrieve(self, queries, top_k=500, query_chunk_size=32):
        if not 1 <= top_k <= len(self.ids):
            raise ValueError("top_k must be between 1 and catalog size")
        predictions, score_maps = {}, {}
        for start in tqdm(range(0, len(queries), query_chunk_size),
                          desc="Full-catalog Contriever retrieval", unit="query batch"):
            batch = queries[start:start+query_chunk_size]
            reviews = [r for q in batch for r in get_query_reviews(q)]
            qvec = self._encode(reviews, "Independent review encoding")
            qvec = qvec.view(len(batch), 5, -1)
            # [batch, 5, catalog_size] exact inner-product scores.
            scores = torch.matmul(qvec, self.item_embeddings.T)
            scores = torch.topk(scores, self.aggregation_top_n, dim=1).values.mean(1)
            values, indices = torch.topk(scores, min(top_k, len(self.ids)), dim=1)
            for query, idx, val in zip(batch, indices.cpu().tolist(), values.float().cpu().tolist()):
                qid = query["query_id"]
                predictions[qid] = [self.ids[i] for i in idx]
                score_maps[qid] = [float(x) for x in val]
        return predictions, score_maps


def weighted_reciprocal_rank_fusion(bm25_ranked, dense_ranked, alpha=0.2, top_k=50):
    """Weighted RRF: alpha/rank_BM25 + (1-alpha)/rank_dense; ranks start at 1."""
    if not 0 <= alpha <= 1 or top_k < 1:
        raise ValueError("alpha must be in [0,1] and top_k must be positive")
    fused, score_maps = {}, {}
    qids = list(dict.fromkeys([*bm25_ranked, *dense_ranked]))
    for qid in qids:
        scores = {}
        for rank, item_id in enumerate(bm25_ranked.get(qid, []), 1):
            scores[item_id] = scores.get(item_id, 0.0) + alpha / rank
        for rank, item_id in enumerate(dense_ranked.get(qid, []), 1):
            scores[item_id] = scores.get(item_id, 0.0) + (1-alpha) / rank
        ranked = sorted(scores.items(), key=lambda x: (-x[1], str(x[0])))[:top_k]
        fused[qid] = [item for item, _ in ranked]
        score_maps[qid] = [float(score) for _, score in ranked]
    return fused, score_maps


class PretrainedCrossEncoder:
    """Original pretrained MS MARCO sequence-classification head; no fine-tuning."""

    def __init__(self, model_name=DEFAULT_CROSS_ENCODER, max_length=256, batch_size=32):
        self.model_name, self.max_length = model_name, int(max_length)
        self.batch_size = int(batch_size)
        start = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(DEVICE).eval()
        self.load_time_sec = time.perf_counter() - start
        self.length_diagnostics = None

    @torch.no_grad()
    def rerank(self, queries, candidates, catalog_by_id, top_k=10):
        predictions, score_maps = {}, {}
        for query in tqdm(queries, desc="Cross-Encoder reranking"):
            qid = query["query_id"]
            ids = candidates.get(qid, [])
            unknown = [x for x in ids if x not in catalog_by_id]
            if unknown:
                raise KeyError(f"Unknown catalog item IDs for {qid}: {unknown[:5]}")
            if not ids:
                predictions[qid], score_maps[qid] = [], []
                continue
            qtext = _ce_query(query)
            product_texts = [get_item_text(catalog_by_id[x]) for x in ids]
            if self.length_diagnostics is None:
                raw = self.tokenizer([qtext]*min(100, len(ids)),
                                     product_texts[:100], truncation=False, padding=False)
                lengths = [len(x) for x in raw["input_ids"]]
                self.length_diagnostics = {
                    "sampled_pairs": len(lengths),
                    "max_untruncated_tokens": max(lengths),
                    "mean_untruncated_tokens": round(float(np.mean(lengths)), 1),
                    "pairs_over_max_length": sum(x > self.max_length for x in lengths),
                    "max_length": self.max_length,
                    "truncation_side": self.tokenizer.truncation_side,
                }
                print("Cross-Encoder length diagnostics:", self.length_diagnostics)
            scores = []
            for start in range(0, len(ids), self.batch_size):
                batch_products = product_texts[start:start+self.batch_size]
                encoded = self.tokenizer([qtext]*len(batch_products), batch_products,
                                         padding=True, truncation=True,
                                         max_length=self.max_length, return_tensors="pt")
                encoded = {k: v.to(DEVICE) for k, v in encoded.items()}
                logits = self.model(**encoded).logits
                if logits.ndim == 2 and logits.shape[-1] > 1:
                    logits = logits[:, -1]
                scores.extend(logits.reshape(-1).float().cpu().tolist())
            ranked = sorted(zip(ids, scores), key=lambda x: (-x[1], str(x[0])))[:top_k]
            predictions[qid] = [x for x, _ in ranked]
            score_maps[qid] = [float(s) for _, s in ranked]
        return predictions, score_maps


def _hit_queries(predictions, qrels, k):
    return {qid for qid, items in predictions.items()
            if set(items[:k]).intersection(qrels.get(qid, []))}


def _save_rankings(path, predictions, scores=None):
    data = {}
    for qid, ids in predictions.items():
        data[str(qid)] = ([{"item_id": item, "score": score}
                           for item, score in zip(ids, scores.get(qid, []))]
                          if scores is not None else ids)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str),
                          encoding="utf-8")


def run_hybrid_crossencoder_experiment(
    catalog, catalog_ids, queries, qrels, bm25_retriever,
    bm25_k=500, dense_k=500, hybrid_k=50, alpha=0.2,
    alpha_sweep=(0.2, 0.5, 0.8), final_k=10,
    dense_model_name=DEFAULT_DENSE_MODEL, dense_max_length=256,
    dense_batch_size=64, dense_aggregation_top_n=1, dense_query_chunk_size=32,
    cross_encoder_name=DEFAULT_CROSS_ENCODER, cross_encoder_max_length=256,
    cross_encoder_batch_size=32, cache_dir="cache/hybrid_dense",
):
    """Validation: BM25/dense retrieval, alpha sweep, then identical CE comparisons."""
    config = {
        "experiment_id": "HYBRID_CE", "name": f"bm25_contriever_rrf_a{alpha:g}_ce",
        "architecture": "bm25_dense_rrf_cross_encoder",
        "training_method": "zero_shot_dense_pretrained_cross_encoder",
        "bm25_retriever": "existing_BM25Retriever_unchanged", "bm25_k": bm25_k,
        "dense_model": dense_model_name, "dense_k": dense_k,
        "dense_max_length": dense_max_length, "dense_pooling": "attention_mask_mean",
        "dense_normalization": "l2", "dense_similarity": "inner_product",
        "dense_aggregation_top_n": dense_aggregation_top_n, "hybrid_k": hybrid_k,
        "rrf_alpha_bm25": alpha, "rrf_formula": "alpha/rank_bm25+(1-alpha)/rank_dense",
        "cross_encoder": cross_encoder_name, "cross_encoder_max_length": cross_encoder_max_length,
        "cross_encoder_batch_size": cross_encoder_batch_size, "final_k": final_k,
        "evaluation_split": "validation", "num_catalog_items": len(catalog),
        "num_validation_queries": len(queries),
    }
    with ExperimentRun(config) as run:
        started = time.perf_counter()
        bm25_candidates, bm25_scores = bm25_retriever.retrieve_with_scores(queries, top_k=bm25_k)
        bm25_time = time.perf_counter() - started

        dense = ContrieverCatalogRetriever(
            catalog, catalog_ids, dense_model_name, dense_max_length,
            dense_batch_size, dense_aggregation_top_n, cache_dir)
        dense_info = dict(dense.cache_info)
        started = time.perf_counter()
        dense_candidates, dense_scores = dense.retrieve(queries, dense_k, dense_query_chunk_size)
        dense_search_time = time.perf_counter() - started

        alpha_runs = {}
        for weight in alpha_sweep:
            ranked, _ = weighted_reciprocal_rank_fusion(
                bm25_candidates, dense_candidates, float(weight), hybrid_k)
            alpha_runs[str(weight)] = {
                "predictions": ranked,
                "metrics": evaluate_recall(ranked, qrels, k=hybrid_k, show_progress=False),
            }
        hybrid_candidates, hybrid_scores = weighted_reciprocal_rank_fusion(
            bm25_candidates, dense_candidates, alpha, hybrid_k)

        catalog_by_id = {x["item_id"]: x for x in catalog}
        cross_encoder = PretrainedCrossEncoder(
            cross_encoder_name, cross_encoder_max_length, cross_encoder_batch_size)
        bm25_top50 = {qid: ids[:hybrid_k] for qid, ids in bm25_candidates.items()}
        started = time.perf_counter()
        bm25_ce, bm25_ce_scores = cross_encoder.rerank(
            queries, bm25_top50, catalog_by_id, final_k)
        bm25_ce_time = time.perf_counter() - started
        started = time.perf_counter()
        hybrid_ce, hybrid_ce_scores = cross_encoder.rerank(
            queries, hybrid_candidates, catalog_by_id, final_k)
        hybrid_ce_time = time.perf_counter() - started

        metrics = {
            "BM25": {**evaluate_recall(bm25_candidates, qrels, 10, False),
                     **evaluate_recall(bm25_candidates, qrels, 50, False)},
            "Dense": {**evaluate_recall(dense_candidates, qrels, 10, False),
                      **evaluate_recall(dense_candidates, qrels, 50, False)},
            "Hybrid": {**evaluate_recall(hybrid_candidates, qrels, 10, False),
                       **evaluate_recall(hybrid_candidates, qrels, hybrid_k, False)},
            "BM25_CrossEncoder": evaluate_recall(bm25_ce, qrels, final_k, False),
            "Hybrid_CrossEncoder": evaluate_recall(hybrid_ce, qrels, final_k, False),
            "alpha_sweep": {key: value["metrics"] for key, value in alpha_runs.items()},
        }
        b_hit, h_hit = _hit_queries(bm25_top50, qrels, hybrid_k), _hit_queries(hybrid_candidates, qrels, hybrid_k)
        b_pre, h_pre = _hit_queries(bm25_top50, qrels, final_k), _hit_queries(hybrid_candidates, qrels, final_k)
        b_post, h_post = _hit_queries(bm25_ce, qrels, final_k), _hit_queries(hybrid_ce, qrels, final_k)
        metrics["candidate_changes"] = {
            "hybrid_top50_new_gold_queries_vs_bm25": len(h_hit-b_hit),
            "hybrid_top50_lost_gold_queries_vs_bm25": len(b_hit-h_hit),
            "bm25_ce_top10_new_gold_queries": len(b_post-b_pre),
            "bm25_ce_top10_lost_gold_queries": len(b_pre-b_post),
            "hybrid_ce_top10_new_gold_queries": len(h_post-h_pre),
            "hybrid_ce_top10_lost_gold_queries": len(h_pre-h_post),
        }
        metrics["timings_sec"] = {
            "bm25_retrieval": round(bm25_time, 3),
            "dense_model_load": round(dense.model_load_time_sec, 3),
            "dense_catalog_encoding": round(dense_info["catalog_encoding_time_sec"], 3),
            "dense_cache_load": round(dense_info["cache_load_time_sec"], 3),
            "dense_query_retrieval_cache_ready": round(dense_search_time, 3),
            "cross_encoder_model_load": round(cross_encoder.load_time_sec, 3),
            "cross_encoder_bm25_top50": round(bm25_ce_time, 3),
            "cross_encoder_hybrid_top50": round(hybrid_ce_time, 3),
        }
        metrics["dense_cache"] = dense_info
        metrics["cross_encoder_input_length_diagnostics"] = cross_encoder.length_diagnostics

        _save_rankings(run.run_dir/"bm25_top500.json", bm25_candidates, bm25_scores)
        _save_rankings(run.run_dir/"dense_top500.json", dense_candidates, dense_scores)
        _save_rankings(run.run_dir/"hybrid_top50.json", hybrid_candidates, hybrid_scores)
        _save_rankings(run.run_dir/"bm25_crossencoder_top10.json", bm25_ce, bm25_ce_scores)
        _save_rankings(run.run_dir/"hybrid_crossencoder_top10.json", hybrid_ce, hybrid_ce_scores)
        for key, value in alpha_runs.items():
            _save_rankings(run.run_dir/f"hybrid_alpha_{key}_top{hybrid_k}.json", value["predictions"])
        run.log_metrics(metrics)
        run.save_predictions(hybrid_ce, hybrid_ce_scores)
        return {"metrics": metrics, "bm25_candidates": bm25_candidates,
                "dense_candidates": dense_candidates, "hybrid_candidates": hybrid_candidates,
                "bm25_crossencoder": bm25_ce, "hybrid_crossencoder": hybrid_ce,
                "run_dir": str(run.run_dir)}


def run_hybrid_submission(
    catalog, catalog_ids, queries, bm25_retriever, bm25_k=500, dense_k=500,
    hybrid_k=50, alpha=0.2, final_k=10, dense_model_name=DEFAULT_DENSE_MODEL,
    dense_max_length=256, dense_batch_size=64, dense_aggregation_top_n=1,
    dense_query_chunk_size=32, cross_encoder_name=DEFAULT_CROSS_ENCODER,
    cross_encoder_max_length=256, cross_encoder_batch_size=32,
    cache_dir="cache/hybrid_dense",
):
    """Test-time counterpart; item_id is used only for mapping and output."""
    bm25_candidates, _ = bm25_retriever.retrieve_with_scores(queries, top_k=bm25_k)
    dense = ContrieverCatalogRetriever(
        catalog, catalog_ids, dense_model_name, dense_max_length,
        dense_batch_size, dense_aggregation_top_n, cache_dir)
    dense_candidates, _ = dense.retrieve(queries, dense_k, dense_query_chunk_size)
    candidates, _ = weighted_reciprocal_rank_fusion(
        bm25_candidates, dense_candidates, alpha, hybrid_k)
    catalog_by_id = {x["item_id"]: x for x in catalog}
    ce = PretrainedCrossEncoder(cross_encoder_name, cross_encoder_max_length,
                                cross_encoder_batch_size)
    predictions, _ = ce.rerank(queries, candidates, catalog_by_id, final_k)
    return predictions
