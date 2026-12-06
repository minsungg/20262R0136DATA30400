"""Trainable BM25 + Bi-Encoder candidate generation and Cross-Encoder reranking."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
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
        "pooling": "cls",
        "normalize": True,
    },
}
DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L6-v2"


def checkpoint_fingerprint(checkpoint_path):
    """Content hash for model, tokenizer, and config files in a saved checkpoint."""
    if not checkpoint_path:
        return None
    path = Path(checkpoint_path)
    if not path.is_dir():
        raise FileNotFoundError(f"Bi-Encoder checkpoint directory not found: {path}")
    digest = hashlib.sha256()
    relevant_files = sorted(
        p for p in path.rglob("*")
        if p.is_file() and (
            p.name in {"config.json", "training_metadata.json", "tokenizer.json",
                       "tokenizer_config.json", "special_tokens_map.json",
                       "vocab.txt", "vocab.json", "merges.txt", "spiece.model"}
            or p.suffix in {".safetensors", ".bin"}
        )
    )
    if not relevant_files:
        raise FileNotFoundError(f"No model weights found in checkpoint: {path}")
    for file_path in relevant_files:
        digest.update(str(file_path.relative_to(path)).encode())
        with file_path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def query_text(query):
    """The fine-tuned Bi-Encoder was trained on five reviews joined with [SEP]."""
    return " [SEP] ".join(get_query_reviews(query))


class DenseCandidateRetriever:
    """Full-catalog dense retrieval from either a pretrained or saved fine-tuned encoder.

    Pretrained mode preserves the independent-five-review/top-N scoring used by the
    zero-shot Bi-Encoder. Fine-tuned mode matches ContrieverLTR training exactly:
    one joined query, attention-mask mean pooling, and L2-normalized vectors.
    """

    def __init__(
        self, catalog, catalog_ids, source="pretrained",
        model_key="contriever_msmarco", checkpoint_path=None,
        max_length=256, batch_size=64, aggregation_top_n=2,
        cache_dir="cache/multistage_dense",
    ):
        if source not in ("pretrained", "fine_tuned"):
            raise ValueError("source must be 'pretrained' or 'fine_tuned'")
        if source == "pretrained" and model_key not in DENSE_MODELS:
            raise ValueError(f"Unknown pretrained Bi-Encoder: {model_key}")
        if source == "fine_tuned":
            if not checkpoint_path:
                raise ValueError("checkpoint_path is required for fine_tuned Bi-Encoder.")
            checkpoint_path = Path(checkpoint_path)
            metadata_path = checkpoint_path / "training_metadata.json"
            if not metadata_path.is_file():
                raise FileNotFoundError(f"Bi-Encoder checkpoint metadata not found: {metadata_path}")
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.model_name = str(checkpoint_path)
            self.query_mode = "joined"
            self.pooling = "mean"
            self.normalize = True
            self.max_length = int(self.metadata["max_length"])
        else:
            cfg = DENSE_MODELS[model_key]
            self.metadata = {}
            self.model_name = cfg["name"]
            self.query_mode = "independent_reviews"
            self.pooling = cfg["pooling"]
            self.normalize = cfg["normalize"]
            self.max_length = int(max_length)

        if len(catalog) != len(catalog_ids) or len(set(catalog_ids)) != len(catalog_ids):
            raise ValueError("catalog and catalog_ids must have matching lengths and unique IDs")
        if not 1 <= aggregation_top_n <= 5:
            raise ValueError("aggregation_top_n must be between 1 and 5")

        self.source = source
        self.model_key = model_key if source == "pretrained" else "fine_tuned"
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path else None
        self.ids = list(catalog_ids)
        self.item_texts = [get_item_text(item) for item in catalog]
        self.device = DEVICE
        self.batch_size = int(batch_size)
        self.aggregation_top_n = int(aggregation_top_n)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.encoder = AutoModel.from_pretrained(self.model_name).to(self.device).eval()

        checkpoint_fingerprint_value = (
            checkpoint_fingerprint(checkpoint_path) if source == "fine_tuned" else None
        )
        self.checkpoint_fingerprint = checkpoint_fingerprint_value

        digest = hashlib.sha256()
        settings = {
            "source": source, "model_name": self.model_name,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_fingerprint": checkpoint_fingerprint_value,
            "pooling": self.pooling, "query_mode": self.query_mode,
            "max_length": self.max_length,
            "aggregation_top_n": self.aggregation_top_n,
            "catalog_ids": [str(x) for x in self.ids],
        }
        digest.update(json.dumps(settings, sort_keys=True).encode())
        for text in self.item_texts:
            digest.update(text.encode("utf-8"))
            digest.update(b"\0")
        self.fingerprint = digest.hexdigest()
        self.cache_dir = Path(cache_dir)
        self.cache_path = self.cache_dir / f"{self.model_key}_{self.fingerprint[:20]}.npy"
        self.metadata_path = self.cache_path.with_suffix(".json")
        self.cache_info = {"cache_hit": False, "encoding_time_sec": 0.0}
        self.item_embeddings = self._load_or_build()

    @torch.no_grad()
    def _encode(self, texts, desc):
        vectors = []
        for start in tqdm(range(0, len(texts), self.batch_size), desc=desc,
                          unit="batch", leave=False):
            tokens = self.tokenizer(
                texts[start:start + self.batch_size], padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            )
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            hidden = self.encoder(**tokens).last_hidden_state
            if self.pooling == "cls":
                pooled = hidden[:, 0]
            else:
                mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            vectors.append(F.normalize(pooled.float(), p=2, dim=-1))
        if not vectors:
            return torch.empty((0, self.encoder.config.hidden_size), device=self.device)
        return torch.cat(vectors)

    def _load_or_build(self):
        if self.cache_path.is_file() and self.metadata_path.is_file():
            try:
                meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                arr = np.load(self.cache_path, mmap_mode="r")
                if meta.get("fingerprint") == self.fingerprint and arr.shape == (
                    len(self.ids), self.encoder.config.hidden_size
                ):
                    self.cache_info["cache_hit"] = True
                    print(f"Loaded dense candidate cache: {self.cache_path}")
                    return torch.from_numpy(np.array(arr, dtype=np.float16, copy=True))
            except (OSError, ValueError, json.JSONDecodeError):
                pass

        print(f"Encoding {len(self.item_texts):,} catalog items with {self.model_name}")
        started = time.perf_counter()
        vectors = self._encode(self.item_texts, "Bi-Encoder catalog encoding")
        self.cache_info["encoding_time_sec"] = round(time.perf_counter() - started, 3)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temp = self.cache_path.with_name(self.cache_path.stem + ".tmp.npy")
        np.save(temp, vectors.cpu().numpy().astype(np.float16))
        temp.replace(self.cache_path)
        self.metadata_path.write_text(json.dumps({
            "fingerprint": self.fingerprint, "source": self.source,
            "model_name": self.model_name, "checkpoint_path": self.checkpoint_path,
            "pooling": self.pooling, "query_mode": self.query_mode,
            "max_length": self.max_length, "num_items": len(self.ids),
            "dtype": "float16",
        }, indent=2), encoding="utf-8")
        return torch.from_numpy(vectors.cpu().numpy().astype(np.float16, copy=True))

    @torch.no_grad()
    def retrieve(self, queries, top_k=500, chunk_size=8):
        if not 1 <= top_k <= len(self.ids):
            raise ValueError(f"top_k must be between 1 and {len(self.ids)}")
        output, score_output = {}, {}
        for start in tqdm(range(0, len(queries), chunk_size),
                          desc="Full-catalog Bi-Encoder retrieval",
                          unit="query batch", leave=False):
            batch_queries = queries[start:start + chunk_size]
            if self.query_mode == "joined":
                query_texts = [query_text(q) for q in batch_queries]
                qvec = self._encode(query_texts, "Joined query encoding")
            else:
                review_texts = [review for q in batch_queries for review in get_query_reviews(q)]
                qvec = self._encode(review_texts, "Review query encoding")
                qvec = qvec.view(len(batch_queries), 5, -1)

            # Keep the catalog matrix on CPU and score it in bounded chunks.
            # This avoids copying the full catalog embedding matrix to GPU.
            best_scores = torch.full(
                (len(batch_queries), top_k), -torch.inf, device=self.device
            )
            best_indices = torch.full(
                (len(batch_queries), top_k), -1, dtype=torch.long, device=self.device
            )
            catalog_chunk_size = max(1024, min(16384, 2_000_000 // max(1, len(batch_queries))))
            for item_start in range(0, len(self.ids), catalog_chunk_size):
                item_end = min(item_start + catalog_chunk_size, len(self.ids))
                item_vectors = self.item_embeddings[item_start:item_end].to(
                    self.device, dtype=torch.float32, non_blocking=True
                )
                if self.query_mode == "joined":
                    chunk_scores = qvec @ item_vectors.T
                else:
                    review_scores = torch.einsum("qrd,nd->qrn", qvec, item_vectors)
                    chunk_scores = torch.topk(
                        review_scores, k=self.aggregation_top_n, dim=1
                    ).values.mean(1)
                chunk_k = min(top_k, item_end - item_start)
                chunk_values, chunk_indices = torch.topk(chunk_scores, k=chunk_k, dim=1)
                chunk_indices = chunk_indices + item_start
                merged_scores = torch.cat([best_scores, chunk_values], dim=1)
                merged_indices = torch.cat([best_indices, chunk_indices], dim=1)
                best_scores, keep = torch.topk(merged_scores, k=top_k, dim=1)
                best_indices = merged_indices.gather(1, keep)
            values, indices = best_scores, best_indices
            for offset, (idx, val) in enumerate(zip(indices.cpu().tolist(), values.float().cpu().tolist())):
                qid = batch_queries[offset]["query_id"]
                output[qid] = [self.ids[i] for i in idx]
                score_output[qid] = [float(x) for x in val]
        return output, score_output


def weighted_rrf(bm25_ranked, dense_ranked, alpha=0.2, top_k=50):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    output, scores_out = {}, {}
    query_ids = list(dict.fromkeys([*bm25_ranked.keys(), *dense_ranked.keys()]))
    for qid in query_ids:
        scores = {}
        for rank, item_id in enumerate(bm25_ranked.get(qid, []), 1):
            scores[item_id] = scores.get(item_id, 0.0) + alpha / rank
        for rank, item_id in enumerate(dense_ranked.get(qid, []), 1):
            scores[item_id] = scores.get(item_id, 0.0) + (1 - alpha) / rank
        ranked = sorted(scores.items(), key=lambda x: (-x[1], str(x[0])))[:top_k]
        output[qid] = [item for item, _ in ranked]
        scores_out[qid] = [float(score) for _, score in ranked]
    return output, scores_out


def build_candidate_maps(
    queries, bm25_retriever, catalog, catalog_ids, dense_source="pretrained",
    dense_model_key="contriever_msmarco", dense_checkpoint_path=None,
    bm25_k=500, dense_k=500, fusion_k=50, alpha=0.2,
    dense_max_length=256, dense_batch_size=64, dense_query_chunk_size=8,
    dense_aggregation_top_n=2, cache_dir="cache/multistage_dense",
):
    """Build candidates with independent full-catalog BM25 and Bi-Encoder searches."""
    bm25_candidates, _ = bm25_retriever.retrieve_with_scores(queries, top_k=bm25_k)
    dense = DenseCandidateRetriever(
        catalog, catalog_ids, source=dense_source, model_key=dense_model_key,
        checkpoint_path=dense_checkpoint_path, max_length=dense_max_length,
        batch_size=dense_batch_size, aggregation_top_n=dense_aggregation_top_n,
        cache_dir=cache_dir,
    )
    dense_candidates, _ = dense.retrieve(
        queries, top_k=dense_k, chunk_size=dense_query_chunk_size
    )
    dense_cache_info = dict(dense.cache_info)
    dense_checkpoint_fingerprint = dense.checkpoint_fingerprint
    del dense
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    fused, _ = weighted_rrf(
        bm25_candidates, dense_candidates, alpha=alpha, top_k=fusion_k
    )
    return {
        "bm25": bm25_candidates, "dense": dense_candidates,
        "fused": fused, "dense_cache": dense_cache_info,
        "dense_checkpoint_fingerprint": dense_checkpoint_fingerprint,
    }


def _training_examples(
    queries, candidate_map, catalog_by_id, negatives_per_query, seed,
    hard_negative_fraction=0.5,
):
    if not 0.0 <= hard_negative_fraction <= 1.0:
        raise ValueError("hard_negative_fraction must be in [0, 1].")
    examples = []
    skipped = 0
    rng = random.Random(seed)
    for query in queries:
        qid, positive_id = query["query_id"], query["item_id"]
        if positive_id not in catalog_by_id:
            skipped += 1
            continue
        candidates = [
            item_id for item_id in candidate_map.get(qid, [])
            if item_id != positive_id and item_id in catalog_by_id
        ]
        hard_count = min(
            len(candidates), int(round(negatives_per_query * hard_negative_fraction))
        )
        hard = candidates[:hard_count]
        remaining = candidates[hard_count:]
        random_count = min(negatives_per_query - len(hard), len(remaining))
        random_negs = rng.sample(remaining, random_count) if random_count else []
        negatives = hard + random_negs
        qtext = query_text(query)
        examples.append((qtext, get_item_text(catalog_by_id[positive_id]), 1.0))
        examples.extend(
            (qtext, get_item_text(catalog_by_id[item_id]), 0.0)
            for item_id in negatives
        )
    if not examples:
        raise ValueError("No Cross-Encoder training pairs were generated.")
    return examples, skipped


class CrossEncoderLTR:
    """Single-score Cross-Encoder trained for this catalog-matching task."""

    def __init__(self, model_name=DEFAULT_CROSS_ENCODER, max_length=256):
        self.model_name = model_name
        self.max_length = int(max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=1
        ).to(DEVICE)
        self.training_stats = {}

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device=DEVICE):
        path = Path(checkpoint_path)
        metadata_path = path / "training_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Cross-Encoder checkpoint metadata not found: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        obj = cls.__new__(cls)
        obj.model_name = str(path)
        obj.max_length = int(metadata["max_length"])
        obj.tokenizer = AutoTokenizer.from_pretrained(path)
        obj.model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        obj.training_stats = metadata.get("training_stats", {})
        return obj

    def save_checkpoint(self, checkpoint_path):
        path = Path(checkpoint_path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)
        (path / "training_metadata.json").write_text(json.dumps({
            "base_model_name": self.model_name,
            "max_length": self.max_length,
            "training_stats": self.training_stats,
        }, indent=2), encoding="utf-8")

    @torch.no_grad()
    def rerank(self, queries, candidate_map, catalog_by_id, top_k=10, batch_size=32):
        if top_k < 1 or batch_size < 1:
            raise ValueError("top_k and batch_size must be positive.")
        self.model.eval()
        model_device = next(self.model.parameters()).device
        item_text_cache = {}
        grouped = {query["query_id"]: [] for query in queries}
        pending_pairs, pending_owners = [], []

        def flush_batch():
            if not pending_pairs:
                return
            encoded = self.tokenizer(
                [pair[0] for pair in pending_pairs],
                [pair[1] for pair in pending_pairs],
                padding=True, truncation=True, max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(model_device) for key, value in encoded.items()}
            logits = self.model(**encoded).logits.reshape(-1).float().cpu().tolist()
            for (qid, item_id), score in zip(pending_owners, logits):
                grouped[qid].append((item_id, float(score)))
            pending_pairs.clear()
            pending_owners.clear()

        total_pairs = sum(len(candidate_map.get(q["query_id"], [])) for q in queries)
        with tqdm(total=total_pairs, desc="Cross-Encoder reranking",
                  unit="pair", leave=False) as progress:
            for query in queries:
                qid = query["query_id"]
                qtext = query_text(query)
                for item_id in candidate_map.get(qid, []):
                    item = catalog_by_id.get(item_id)
                    if item is None:
                        continue
                    if item_id not in item_text_cache:
                        item_text_cache[item_id] = get_item_text(item)
                    pending_pairs.append((qtext, item_text_cache[item_id]))
                    pending_owners.append((qid, item_id))
                    if len(pending_pairs) >= batch_size:
                        flush_batch()
                    progress.update(1)
            flush_batch()

        predictions, score_map = {}, {}
        for query in queries:
            qid = query["query_id"]
            ranked = sorted(
                grouped[qid], key=lambda x: (-x[1], str(x[0]))
            )[:top_k]
            predictions[qid] = [item for item, _ in ranked]
            score_map[qid] = [score for _, score in ranked]
        return predictions, score_map


def train_crossencoder_ltr(
    train_queries, train_candidates, validation_queries, validation_candidates,
    qrels_validation, catalog, base_model_name=DEFAULT_CROSS_ENCODER,
    checkpoint_dir="outputs/models/crossencoder", max_length=256,
    epochs=2, batch_size=16, learning_rate=2e-5, warmup_ratio=0.06,
    negatives_per_query=16, weight_decay=0.01, use_amp=True, seed=42,
    inference_batch_size=64, final_k=10, hard_negative_fraction=0.5,
    pipeline_metadata=None,
):
    """Fine-tune a pretrained Cross-Encoder on candidate-derived positive/negative pairs.

    The validation set is used only for model selection. Training candidates always
    receive the gold item as a positive, even if BM25+Bi-Encoder retrieval missed it.
    """
    if epochs < 1 or batch_size < 1 or negatives_per_query < 1:
        raise ValueError("epochs, batch_size, and negatives_per_query must be positive.")
    if max_length < 8 or learning_rate <= 0 or inference_batch_size < 1:
        raise ValueError("max_length, learning_rate, and inference_batch_size must be positive.")
    if not 0.0 <= warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1).")
    catalog_by_id = {item["item_id"]: item for item in catalog}
    examples, skipped = _training_examples(
        train_queries, train_candidates, catalog_by_id, negatives_per_query,
        seed, hard_negative_fraction=hard_negative_fraction,
    )
    model = CrossEncoderLTR(base_model_name, max_length)
    optimizer = torch.optim.AdamW(
        model.model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    steps_per_epoch = math.ceil(len(examples) / batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = math.ceil(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    amp_enabled = bool(use_amp and DEVICE.type == "cuda")
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    scaler_enabled = amp_enabled and amp_dtype == torch.float16
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
    best_recall = -1.0
    best_epoch = 0
    best_predictions = None
    best_state = None
    epoch_losses = []
    positive_count = sum(1 for example in examples if example[2] > 0.5)
    negative_count = len(examples) - positive_count
    if negative_count == 0:
        raise ValueError("Cross-Encoder training requires at least one negative example.")
    positive_weight_value = negative_count / max(positive_count, 1)
    started = time.perf_counter()

    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(examples)
        model.model.train()
        progress = tqdm(range(steps_per_epoch),
                        desc=f"Cross-Encoder epoch {epoch + 1}/{epochs}",
                        unit="step", leave=False)
        running_loss = 0.0
        for step in progress:
            batch = examples[step * batch_size:(step + 1) * batch_size]
            encoded = model.tokenizer(
                [x[0] for x in batch], [x[1] for x in batch],
                padding=True, truncation=True, max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(DEVICE) for k, v in encoded.items()}
            labels = torch.tensor([x[2] for x in batch], dtype=torch.float32, device=DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=amp_dtype, enabled=amp_enabled):
                logits = model.model(**encoded).logits.reshape(-1).float()
                positive_weight = torch.tensor(
                    [positive_weight_value], dtype=torch.float32, device=DEVICE
                )
                loss = F.binary_cross_entropy_with_logits(
                    logits, labels, pos_weight=positive_weight
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.detach().cpu())
            progress.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        epoch_loss = running_loss / max(steps_per_epoch, 1)
        epoch_losses.append(epoch_loss)
        model.model.eval()
        val_predictions, _ = model.rerank(
            validation_queries, validation_candidates, catalog_by_id,
            top_k=final_k, batch_size=inference_batch_size,
        )
        val_metrics = evaluate_recall(val_predictions, qrels_validation, k=final_k, show_progress=False)
        recall = float(val_metrics[f"Recall@{final_k}"])
        if recall >= best_recall:
            best_recall = recall
            best_epoch = epoch + 1
            best_predictions = val_predictions
            # Keep the best weights on CPU; reloading a second model on GPU can OOM.
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.model.state_dict().items()
            }
            model.training_stats = {
                "base_model_name": base_model_name, "max_length": max_length,
                "epochs_requested": epochs, "best_epoch": best_epoch,
                "best_validation_recall": best_recall,
                "learning_rate": learning_rate, "warmup_ratio": warmup_ratio,
                "batch_size": batch_size, "negatives_per_query": negatives_per_query,
                "hard_negative_fraction": hard_negative_fraction,
                "positive_count": positive_count, "negative_count": negative_count,
                "positive_weight": positive_weight_value,
                "weight_decay": weight_decay, "use_amp": amp_enabled,
                "num_training_pairs": len(examples), "skipped_training_queries": skipped,
                "pipeline_metadata": pipeline_metadata or {},
                "epoch_losses": epoch_losses,
            }
        print(f"Cross-Encoder epoch {epoch + 1}: loss={epoch_loss:.4f}, Recall@{final_k}={recall:.4f}")

    training_time = round(time.perf_counter() - started, 3)
    if best_state is None:
        raise RuntimeError("Cross-Encoder training did not produce a valid checkpoint.")
    model.model.load_state_dict(best_state)
    model.training_stats.update({
        "training_time_sec": training_time,
        "best_epoch": best_epoch,
    })
    model.save_checkpoint(checkpoint_dir)
    return model, best_predictions, {
        **model.training_stats,
        "training_time_sec": training_time,
        "best_epoch": best_epoch,
        "best_validation_recall": best_recall,
    }


def run_multistage_experiment(
    train_queries, validation_queries, qrels_validation, catalog, catalog_ids,
    bm25_retriever, dense_source="pretrained", dense_model_key="contriever_msmarco",
    dense_checkpoint_path=None, bm25_k=500, dense_k=500, fusion_k=50,
    rrf_alpha=0.2, dense_max_length=256, dense_batch_size=64,
    dense_query_chunk_size=8, dense_aggregation_top_n=2,
    cross_encoder_name=DEFAULT_CROSS_ENCODER, cross_encoder_checkpoint_dir=None,
    cross_encoder_max_length=256, cross_encoder_epochs=2,
    cross_encoder_batch_size=16, cross_encoder_learning_rate=2e-5,
    cross_encoder_warmup_ratio=0.06, cross_encoder_negatives_per_query=16,
    cross_encoder_use_amp=True, inference_batch_size=64, final_k=10,
    cache_dir="cache/multistage_dense", hard_negative_fraction=0.5,
    bm25_metadata=None,
):
    """Generate train/validation candidates, train CE, and evaluate its best checkpoint."""
    all_queries = list(train_queries) + list(validation_queries)
    candidate_result = build_candidate_maps(
        all_queries, bm25_retriever, catalog, catalog_ids,
        dense_source=dense_source, dense_model_key=dense_model_key,
        dense_checkpoint_path=dense_checkpoint_path,
        bm25_k=bm25_k, dense_k=dense_k, fusion_k=fusion_k,
        alpha=rrf_alpha, dense_max_length=dense_max_length,
        dense_batch_size=dense_batch_size,
        dense_query_chunk_size=dense_query_chunk_size,
        dense_aggregation_top_n=dense_aggregation_top_n,
        cache_dir=cache_dir,
    )
    train_ids = {q["query_id"] for q in train_queries}
    train_candidates = {qid: ids for qid, ids in candidate_result["fused"].items() if qid in train_ids}
    validation_candidates = {
        q["query_id"]: candidate_result["fused"].get(q["query_id"], [])
        for q in validation_queries
    }
    if cross_encoder_checkpoint_dir is None:
        raise ValueError("cross_encoder_checkpoint_dir must be provided for the trained reranker.")
    model, predictions, ce_stats = train_crossencoder_ltr(
        train_queries, train_candidates, validation_queries, validation_candidates,
        qrels_validation, catalog, base_model_name=cross_encoder_name,
        checkpoint_dir=cross_encoder_checkpoint_dir,
        max_length=cross_encoder_max_length, epochs=cross_encoder_epochs,
        batch_size=cross_encoder_batch_size, learning_rate=cross_encoder_learning_rate,
        warmup_ratio=cross_encoder_warmup_ratio,
        negatives_per_query=cross_encoder_negatives_per_query,
        use_amp=cross_encoder_use_amp, inference_batch_size=inference_batch_size,
        final_k=final_k, hard_negative_fraction=hard_negative_fraction,
        pipeline_metadata={
            "dense_source": dense_source, "dense_model_key": dense_model_key,
            "dense_checkpoint_path": str(dense_checkpoint_path) if dense_checkpoint_path else None,
            "dense_checkpoint_fingerprint": candidate_result["dense_checkpoint_fingerprint"],
            "bm25_k": bm25_k, "dense_k": dense_k, "fusion_k": fusion_k,
            "rrf_alpha": rrf_alpha, "dense_max_length": dense_max_length,
            "dense_aggregation_top_n": dense_aggregation_top_n,
            "bm25_config": bm25_metadata or {},
        },
    )
    alpha_values = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    alpha_sweep = {}
    for alpha_value in alpha_values:
        fused_at_alpha, _ = weighted_rrf(
            candidate_result["bm25"], candidate_result["dense"],
            alpha=alpha_value, top_k=fusion_k,
        )
        alpha_sweep[str(alpha_value)] = evaluate_recall(
            {q["query_id"]: fused_at_alpha[q["query_id"]] for q in validation_queries},
            qrels_validation, k=fusion_k, show_progress=False,
        )

    metrics = {
        "RRF_alpha_sweep": alpha_sweep,
        "BM25": evaluate_recall(
            {q["query_id"]: candidate_result["bm25"][q["query_id"]] for q in validation_queries},
            qrels_validation, k=fusion_k, show_progress=False,
        ),
        "Dense": evaluate_recall(
            {q["query_id"]: candidate_result["dense"][q["query_id"]] for q in validation_queries},
            qrels_validation, k=fusion_k, show_progress=False,
        ),
        "Hybrid": evaluate_recall(validation_candidates, qrels_validation, k=fusion_k, show_progress=False),
        "Trained_CrossEncoder": evaluate_recall(predictions, qrels_validation, k=final_k, show_progress=False),
        "CrossEncoder_training": ce_stats,
        "Dense_cache": candidate_result["dense_cache"],
        "settings": {
            "dense_source": dense_source, "dense_model_key": dense_model_key,
            "dense_checkpoint_path": dense_checkpoint_path,
            "dense_max_length": None if dense_source == "fine_tuned" else dense_max_length,
            "dense_query_representation": "joined_five_reviews" if dense_source == "fine_tuned" else "five_independent_reviews",
            "dense_batch_size": dense_batch_size,
            "dense_query_chunk_size": dense_query_chunk_size,
            "dense_aggregation_top_n": dense_aggregation_top_n,
            "bm25_k": bm25_k, "dense_k": dense_k, "fusion_k": fusion_k,
            "rrf_alpha_bm25": rrf_alpha, "cross_encoder_base": cross_encoder_name,
            "cross_encoder_checkpoint": str(cross_encoder_checkpoint_dir),
            "cross_encoder_max_length": cross_encoder_max_length,
            "cross_encoder_epochs": cross_encoder_epochs,
            "cross_encoder_batch_size": cross_encoder_batch_size,
            "cross_encoder_learning_rate": cross_encoder_learning_rate,
            "cross_encoder_warmup_ratio": cross_encoder_warmup_ratio,
            "cross_encoder_negatives_per_query": cross_encoder_negatives_per_query,
            "cross_encoder_hard_negative_fraction": hard_negative_fraction,
            "final_k": final_k,
        },
    }
    return {
        "metrics": metrics, "predictions": predictions,
        "cross_encoder_checkpoint": str(cross_encoder_checkpoint_dir),
    }
