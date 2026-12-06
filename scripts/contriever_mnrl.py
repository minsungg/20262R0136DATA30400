"""Full-encoder Contriever fine-tuning and cached inference utilities."""
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm

from .config import DEVICE
from .text_utils import get_item_text, get_query_reviews

DEFAULT_MODEL_NAME = "facebook/contriever-msmarco"
OBJECTIVES = ("pointwise", "pairwise", "listwise", "multiple_negatives")
NEGATIVE_STRATEGIES = ("in_batch", "bm25_hard")
LOGIT_SCALE = 20.0


def find_latest_ltr_checkpoint(experiment_root="experiments/runs"):
    """Find the newest complete fine-tuned Contriever checkpoint on disk."""
    root = Path(experiment_root)
    candidates = []
    if root.is_dir():
        for metadata_path in root.glob("*/checkpoint/training_metadata.json"):
            checkpoint_dir = metadata_path.parent
            has_weights = (
                (checkpoint_dir / "model.safetensors").is_file()
                or (checkpoint_dir / "pytorch_model.bin").is_file()
            )
            if has_weights and (checkpoint_dir / "config.json").is_file():
                candidates.append(checkpoint_dir)
    if not candidates:
        raise FileNotFoundError(
            f"No complete fine-tuned Contriever checkpoint found under {root.resolve()}. "
            "Run the fine-tuning cell first, or restore its checkpoint directory."
        )
    return max(
        candidates,
        key=lambda path: (path / "training_metadata.json").stat().st_mtime,
    )


class ContrieverLTR:
    """Shared-weight Contriever bi-encoder; no projection head is used."""

    def __init__(self, model_name=DEFAULT_MODEL_NAME, max_length=512):
        self.model_name = model_name
        self.max_length = int(max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name).to(DEVICE)
        self.encoder.config.use_cache = False
        self.encoder.gradient_checkpointing_enable()
        self.training_stats = {}

    @classmethod
    def from_checkpoint(cls, checkpoint_dir, device=DEVICE):
        checkpoint_dir = Path(checkpoint_dir)
        metadata_path = checkpoint_dir / "training_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Checkpoint metadata not found: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        obj = cls.__new__(cls)
        obj.model_name = str(checkpoint_dir)
        obj.max_length = int(metadata["max_length"])
        obj.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        obj.encoder = AutoModel.from_pretrained(checkpoint_dir).to(device)
        obj.encoder.config.use_cache = False
        obj.encoder.gradient_checkpointing_disable()
        obj.encoder.eval()
        obj.training_stats = metadata.get("training_stats", {})
        return obj

    def save_checkpoint(self, checkpoint_dir):
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(checkpoint_dir, safe_serialization=True)
        self.tokenizer.save_pretrained(checkpoint_dir)
        metadata = {
            "base_model_name": self.model_name,
            "max_length": self.max_length,
            "training_stats": self.training_stats,
        }
        temp = checkpoint_dir / "training_metadata.json.tmp"
        temp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        temp.replace(checkpoint_dir / "training_metadata.json")

    def _encode(self, texts, encode_batch_size=None):
        """Encode texts; chunking bounds each Transformer forward's activation peak."""
        if not texts:
            return torch.empty(
                (0, self.encoder.config.hidden_size),
                device=DEVICE,
                dtype=next(self.encoder.parameters()).dtype,
            )
        chunk_size = int(encode_batch_size or len(texts))
        if chunk_size < 1:
            raise ValueError("encode_batch_size must be positive")
        outputs = []
        for start in range(0, len(texts), chunk_size):
            tokens = self.tokenizer(
                texts[start:start + chunk_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokens = {key: value.to(DEVICE) for key, value in tokens.items()}
            output = self.encoder(**tokens)
            mask = tokens["attention_mask"].unsqueeze(-1).to(
                output.last_hidden_state.dtype
            )
            pooled = (
                (output.last_hidden_state * mask).sum(dim=1)
                / mask.sum(dim=1).clamp_min(1)
            )
            outputs.append(nn.functional.normalize(pooled, p=2, dim=-1))
        return torch.cat(outputs, dim=0)

    @torch.no_grad()
    def _encode_inference(self, texts, batch_size, label):
        vectors = []
        self.encoder.eval()
        for start in tqdm(range(0, len(texts), batch_size), desc=label, unit="batch", leave=False):
            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.bfloat16 if DEVICE.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16,
                enabled=DEVICE.type == "cuda",
            ):
                vectors.append(self._encode(texts[start:start + batch_size]).float())
        if not vectors:
            return torch.empty((0, self.encoder.config.hidden_size), device=DEVICE)
        return torch.cat(vectors, dim=0)

    @torch.no_grad()
    def score_candidate_groups(
        self, query_review_groups, candidate_texts, batch_size=256,
        item_cache_dir=None, cache_key=None, item_cache_texts=None,
    ):
        """Score candidate groups; optionally persist unique item embeddings as FP16."""
        if len(query_review_groups) != len(candidate_texts):
            raise ValueError("query_review_groups and candidate_texts must have equal lengths")
        self.encoder.eval()
        query_texts = [" [SEP] ".join(reviews) for reviews in query_review_groups]
        unique_queries = list(dict.fromkeys(query_texts))
        candidate_unique_items = list(dict.fromkeys(item for group in candidate_texts for item in group))
        unique_items = list(dict.fromkeys(item_cache_texts)) if item_cache_texts is not None else candidate_unique_items
        missing_items = set(candidate_unique_items).difference(unique_items)
        if missing_items:
            raise ValueError(f"{len(missing_items)} candidate item texts are missing from item_cache_texts.")

        query_vectors = self._encode_inference(
            unique_queries, batch_size, "LTR query encoding"
        )
        cache_hit = False
        cache_path = None
        if item_cache_dir is not None:
            cache_dir = Path(item_cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            digest.update(str(cache_key or self.model_name).encode("utf-8"))
            digest.update(str(self.max_length).encode("utf-8"))
            for item_text in unique_items:
                digest.update(item_text.encode("utf-8"))
                digest.update(b"\0")
            fingerprint = digest.hexdigest()
            cache_path = cache_dir / f"items_{fingerprint[:20]}.npy"
            metadata_path = cache_path.with_suffix(".json")
            if cache_path.is_file() and metadata_path.is_file():
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    if metadata.get("fingerprint") == fingerprint and metadata.get("count") == len(unique_items):
                        array = np.load(cache_path, mmap_mode="r", allow_pickle=False)
                        if array.shape == (len(unique_items), self.encoder.config.hidden_size) and array.dtype == np.float16:
                            item_vectors = torch.from_numpy(np.asarray(array).copy()).to(DEVICE, dtype=torch.float32)
                            cache_hit = True
                except (OSError, ValueError, json.JSONDecodeError):
                    cache_hit = False
            if not cache_hit:
                item_vectors = self._encode_inference(
                    unique_items, batch_size, "LTR item encoding"
                )
                temp_path = cache_path.with_name(cache_path.name + ".tmp")
                with temp_path.open("wb") as file:
                    np.save(file, item_vectors.cpu().numpy().astype(np.float16), allow_pickle=False)
                temp_path.replace(cache_path)
                temp_meta = metadata_path.with_name(metadata_path.name + ".tmp")
                temp_meta.write_text(json.dumps({
                    "fingerprint": fingerprint,
                    "count": len(unique_items),
                    "dimension": self.encoder.config.hidden_size,
                    "dtype": "float16",
                    "max_length": self.max_length,
                    "cache_key": str(cache_key or self.model_name),
                }, indent=2), encoding="utf-8")
                temp_meta.replace(metadata_path)
        else:
            item_vectors = self._encode_inference(
                unique_items, batch_size, "LTR item encoding"
            )

        query_index = {text: i for i, text in enumerate(unique_queries)}
        item_index = {text: i for i, text in enumerate(unique_items)}
        outputs = []
        for query_text, candidates in zip(query_texts, candidate_texts):
            if not candidates:
                outputs.append([])
                continue
            indices = torch.tensor(
                [item_index[text] for text in candidates], dtype=torch.long, device=DEVICE
            )
            scores = item_vectors.index_select(0, indices) @ query_vectors[query_index[query_text]]
            outputs.append(scores.float().cpu().tolist())
        self.last_cache_info = {
            "item_cache_hit": cache_hit,
            "item_cache_path": str(cache_path) if cache_path else None,
            "num_unique_items": len(unique_items),
        }
        return outputs


def _build_batch_candidates(batch, lookup, negative_strategy, hard_negative_candidates,
                            negatives_per_query, rng):
    positive_ids = [row[2] for row in batch]
    if negative_strategy == "in_batch":
        candidate_ids = list(dict.fromkeys(positive_ids))
        row_candidates = [candidate_ids for _ in batch]
    else:
        row_candidates = []
        for query_id, _, positive_id in batch:
            pool = list(dict.fromkeys(
                item_id for item_id in hard_negative_candidates.get(query_id, [])
                if item_id != positive_id and item_id in lookup
            ))
            if not pool:
                raise ValueError(
                    f"No BM25 hard negatives found for query {query_id}. "
                    "Increase HARD_NEGATIVE_CANDIDATE_K or inspect the BM25 pool."
                )
            selected = rng.sample(pool, min(negatives_per_query, len(pool)))
            row_candidates.append([positive_id, *selected])
        candidate_ids = list(dict.fromkeys(
            item_id for group in row_candidates for item_id in group
        ))

    candidate_index = {item_id: i for i, item_id in enumerate(candidate_ids)}
    valid_mask = torch.zeros((len(batch), len(candidate_ids)), dtype=torch.bool, device=DEVICE)
    positive_mask = torch.zeros_like(valid_mask)
    for row_index, (row, allowed_ids) in enumerate(zip(batch, row_candidates)):
        positive_id = row[2]
        for item_id in allowed_ids:
            col = candidate_index[item_id]
            valid_mask[row_index, col] = True
            if item_id == positive_id:
                positive_mask[row_index, col] = True
    return candidate_ids, [lookup[item_id] for item_id in candidate_ids], valid_mask, positive_mask


def _ranking_loss(logits, valid_mask, positive_mask, objective, pointwise_pos_weight=None):
    if objective == "pointwise":
        selected_logits = logits[valid_mask]
        selected_labels = positive_mask[valid_mask].to(logits.dtype)
        pos_weight = None
        if pointwise_pos_weight is not None:
            pos_weight = torch.tensor(float(pointwise_pos_weight), device=logits.device, dtype=logits.dtype)
        return nn.functional.binary_cross_entropy_with_logits(
            selected_logits, selected_labels, pos_weight=pos_weight
        )
    row_losses = []
    for row_index in range(logits.shape[0]):
        valid = valid_mask[row_index]
        positive = positive_mask[row_index] & valid
        negative = valid & ~positive
        positive_scores = logits[row_index][positive]
        negative_scores = logits[row_index][negative]
        if positive_scores.numel() == 0:
            raise RuntimeError("A training query has no positive candidate.")
        if objective == "pairwise":
            if negative_scores.numel() == 0:
                continue
            row_losses.append(nn.functional.softplus(
                negative_scores.unsqueeze(0) - positive_scores.unsqueeze(1)
            ).mean())
        elif objective in ("listwise", "multiple_negatives"):
            row_losses.append(
                torch.logsumexp(logits[row_index][valid], dim=0)
                - torch.logsumexp(positive_scores, dim=0)
            )
        else:
            raise ValueError(f"Unsupported objective: {objective}")
    return torch.stack(row_losses).mean() if row_losses else logits.sum() * 0.0


def train_contriever_ltr(
    train_queries, catalog, objective="multiple_negatives", negative_strategy="in_batch",
    hard_negative_candidates=None, negatives_per_query=4, epochs=5, batch_size=64,
    learning_rate=3e-5, max_length=512, warmup_ratio=0.06, use_amp=True,
    drop_last=True, seed=42, model_name=DEFAULT_MODEL_NAME,
    encode_batch_size=32, checkpoint_dir=None, pointwise_pos_weight=None,
):
    """Fine-tune the complete Contriever encoder with configurable objectives."""
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    if negative_strategy not in NEGATIVE_STRATEGIES:
        raise ValueError(f"negative_strategy must be one of {NEGATIVE_STRATEGIES}, got {negative_strategy!r}")
    if negative_strategy == "bm25_hard" and hard_negative_candidates is None:
        raise ValueError("hard_negative_candidates is required for bm25_hard training.")
    if min(negatives_per_query, encode_batch_size, batch_size, epochs) < 1:
        raise ValueError("batch_size, encode_batch_size, epochs and negatives_per_query must be positive.")

    lookup = {item["item_id"]: get_item_text(item) for item in catalog}
    examples = [
        (query["query_id"], " [SEP] ".join(get_query_reviews(query)), query["item_id"])
        for query in train_queries if query["item_id"] in lookup
    ]
    if not examples:
        raise ValueError("No valid training examples were created.")
    steps_per_epoch = len(examples) // batch_size if drop_last else math.ceil(len(examples) / batch_size)
    if steps_per_epoch < 1:
        raise ValueError(f"Need at least one batch of size {batch_size}; got {len(examples)}.")
    total_steps = steps_per_epoch * epochs
    warmup_steps = math.ceil(total_steps * warmup_ratio)

    model = ContrieverLTR(model_name=model_name, max_length=max_length)
    optimizer = torch.optim.AdamW(model.encoder.parameters(), lr=learning_rate)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    amp_enabled = bool(use_amp and DEVICE.type == "cuda")
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    scaler_enabled = amp_enabled and amp_dtype == torch.float16
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    stats = {
        "num_examples": len(examples), "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps, "warmup_steps": warmup_steps,
        "learning_rate": learning_rate, "batch_size": batch_size,
        "encode_batch_size": encode_batch_size, "epochs": epochs,
        "max_length": max_length, "warmup_ratio": warmup_ratio,
        "amp_enabled": amp_enabled, "amp_dtype": str(amp_dtype) if amp_enabled else None,
        "drop_last": drop_last, "model_name": model_name, "objective": objective,
        "negative_strategy": negative_strategy,
        "negatives_per_query": negatives_per_query if negative_strategy == "bm25_hard" else None,
        "logit_scale": LOGIT_SCALE, "encoder_training": "full_finetuning_no_projection_head",
        "pointwise_pos_weight": pointwise_pos_weight if objective == "pointwise" else None,
    }

    started = time.perf_counter()
    for epoch in range(epochs):
        epoch_examples = list(examples)
        random.Random(seed + epoch).shuffle(epoch_examples)
        rng = random.Random(seed + 10_000 + epoch)
        model.encoder.train()
        progress = tqdm(range(steps_per_epoch), desc=f"{objective}/{negative_strategy} epoch {epoch + 1}/{epochs}", unit="step", leave=False)
        for step in progress:
            batch = epoch_examples[step * batch_size:(step + 1) * batch_size]
            if drop_last and len(batch) < batch_size:
                continue
            query_texts = [row[1] for row in batch]
            _, item_texts, valid_mask, positive_mask = _build_batch_candidates(
                batch, lookup, negative_strategy, hard_negative_candidates or {},
                negatives_per_query, rng,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=amp_dtype, enabled=amp_enabled):
                query_vectors = model._encode(query_texts, encode_batch_size=encode_batch_size)
                item_vectors = model._encode(item_texts, encode_batch_size=encode_batch_size)
                logits = (query_vectors @ item_vectors.T) * LOGIT_SCALE
                loss = _ranking_loss(logits, valid_mask, positive_mask, objective, pointwise_pos_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            progress.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

    stats["training_time_sec"] = round(time.perf_counter() - started, 3)
    model.encoder.gradient_checkpointing_disable()
    model.encoder.eval()
    model.training_stats = stats
    if checkpoint_dir is not None:
        stats["checkpoint_dir"] = str(checkpoint_dir)
        model.training_stats = stats
        model.save_checkpoint(checkpoint_dir)
    return model, stats["training_time_sec"]
