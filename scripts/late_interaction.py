"""Full-encoder Contriever Late Interaction (MaxSim) fine-tuning and inference."""
import hashlib
import json
import math
import random
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from tqdm.auto import tqdm

from .config import DEVICE
from .text_utils import get_item_text, get_query_reviews
from .contriever_mnrl import (
    DEFAULT_MODEL_NAME, OBJECTIVES, NEGATIVE_STRATEGIES,
    _build_batch_candidates, _ranking_loss,
)

LOGIT_SCALE = 20.0
DEFAULT_PAIR_CHUNK_SIZE = 4


def find_latest_lateinteraction_checkpoint(experiment_root="experiments/runs"):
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
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata.get("architecture") == "late_interaction":
                    candidates.append(checkpoint_dir)
    if not candidates:
        raise FileNotFoundError(
            f"No complete Late Interaction checkpoint found under {root.resolve()}. "
            "Run the Late Interaction fine-tuning cell first."
        )
    return max(candidates, key=lambda p: (p / "training_metadata.json").stat().st_mtime)


class LateInteractionEmbeddingCache:
    """SQLite cache of variable-length FP16 token embeddings (not pooled vectors)."""

    def __init__(self, model, cache_dir="cache/lateinteraction"):
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        digest.update(str(model.tokenizer.name_or_path).encode())
        digest.update(str(model.max_length).encode())
        for name, tensor in sorted(model.encoder.state_dict().items()):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        digest.update(b"lateinteraction_maxsim_content_tokens_fp16_v1")
        self.fingerprint = digest.hexdigest()[:24]
        self.db_path = self.cache_dir / f"{self.fingerprint}.sqlite"
        self.connection = sqlite3.connect(str(self.db_path))
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS embeddings (
                text_hash TEXT PRIMARY KEY,
                token_count INTEGER NOT NULL,
                hidden_dim INTEGER NOT NULL,
                embedding BLOB NOT NULL
            )
        """)
        self.connection.commit()

    @staticmethod
    def _hash(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @torch.no_grad()
    def get_many(self, texts, batch_size=32, desc=None):
        hashes = [self._hash(text) for text in texts]
        found = {}
        for key in set(hashes):
            row = self.connection.execute(
                "SELECT token_count, hidden_dim, embedding FROM embeddings WHERE text_hash=?",
                (key,),
            ).fetchone()
            if row:
                count, hidden, blob = row
                array = np.frombuffer(blob, dtype=np.float16).reshape(count, hidden).copy()
                found[key] = torch.from_numpy(array).to(DEVICE, dtype=torch.float32)

        missing_by_hash = {}
        for value, key in zip(texts, hashes):
            if key not in found:
                missing_by_hash.setdefault(key, value)
        missing = list(missing_by_hash.items())
        for start in tqdm(range(0, len(missing), batch_size), desc=desc or "Late Interaction item cache",
                          unit="batch", disable=(desc is None or not missing)):
            chunk = missing[start:start + batch_size]
            token_vectors = self.model.encode_tokens(
                [value for _, value in chunk], batch_size=batch_size
            )
            for (key, _), vector in zip(chunk, token_vectors):
                array = vector.detach().cpu().to(torch.float16).contiguous().numpy()
                self.connection.execute(
                    "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                    (key, int(array.shape[0]), int(array.shape[1]),
                     sqlite3.Binary(array.tobytes())),
                )
                found[key] = torch.from_numpy(array.copy()).to(DEVICE, dtype=torch.float32)
            self.connection.commit()
        return [found[key] for key in hashes]

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None


class LateInteractionLTR:
    """Contriever token encoder scored with query-to-document MaxSim; no projection head."""

    def __init__(self, model_name=DEFAULT_MODEL_NAME, max_length=256):
        self.model_name = model_name
        self.max_length = int(max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name).to(DEVICE)
        self.encoder.config.use_cache = False
        self.encoder.gradient_checkpointing_enable()
        self.hidden = int(self.encoder.config.hidden_size)
        self.training_stats = {}
        self._embedding_cache = None
        self.last_cache_info = {}

    @classmethod
    def from_checkpoint(cls, checkpoint_dir, device=DEVICE):
        checkpoint_dir = Path(checkpoint_dir)
        metadata = json.loads((checkpoint_dir / "training_metadata.json").read_text(encoding="utf-8"))
        obj = cls.__new__(cls)
        obj.model_name = str(checkpoint_dir)
        obj.max_length = int(metadata["max_length"])
        obj.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        obj.encoder = AutoModel.from_pretrained(checkpoint_dir).to(device)
        obj.encoder.config.use_cache = False
        obj.encoder.gradient_checkpointing_disable()
        obj.encoder.eval()
        obj.hidden = int(obj.encoder.config.hidden_size)
        obj.training_stats = metadata.get("training_stats", {})
        obj._embedding_cache = None
        obj.last_cache_info = {}
        return obj

    def save_checkpoint(self, checkpoint_dir):
        path = Path(checkpoint_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)
        metadata = {
            "architecture": "late_interaction",
            "base_model_name": self.model_name,
            "max_length": self.max_length,
            "training_stats": self.training_stats,
        }
        temp = path / "training_metadata.json.tmp"
        temp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        temp.replace(path / "training_metadata.json")

    def _encode_batch(self, texts):
        tokens = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length,
            return_tensors="pt", return_special_tokens_mask=True,
        )
        special = tokens.pop("special_tokens_mask").to(DEVICE).bool()
        tokens = {key: value.to(DEVICE) for key, value in tokens.items()}
        output = self.encoder(**tokens).last_hidden_state
        mask = tokens["attention_mask"].bool() & ~special
        # Retain a valid token for edge cases where tokenizer marks all tokens special.
        empty = ~mask.any(dim=1)
        if empty.any():
            mask[empty] = tokens["attention_mask"][empty].bool()
        vectors = nn.functional.normalize(output, p=2, dim=-1)
        return vectors, mask

    def encode_tokens(self, texts, batch_size=32):
        chunks = []
        for start in range(0, len(texts), batch_size):
            vectors, masks = self._encode_batch(texts[start:start + batch_size])
            chunks.extend([
                vectors[i][masks[i]].contiguous()
                for i in range(vectors.shape[0])
            ])
        return chunks

    def _encode_padded(self, texts, batch_size=32):
        vectors, masks = [], []
        for start in range(0, len(texts), batch_size):
            v, m = self._encode_batch(texts[start:start + batch_size])
            vectors.append(v)
            masks.append(m)
        if not vectors:
            return (
                torch.empty((0, 0, self.hidden), device=DEVICE),
                torch.empty((0, 0), dtype=torch.bool, device=DEVICE),
            )
        # Each tokenizer chunk may have a different local padded length.
        # Pad chunk outputs to a common length before concatenating them.
        max_tokens = max(value.shape[1] for value in vectors)
        padded_vectors = [
            nn.functional.pad(value, (0, 0, 0, max_tokens - value.shape[1]))
            for value in vectors
        ]
        padded_masks = [
            nn.functional.pad(mask, (0, max_tokens - mask.shape[1]), value=False)
            for mask in masks
        ]
        return torch.cat(padded_vectors), torch.cat(padded_masks)

    @staticmethod
    def _maxsim_scores(query_vectors, query_mask, item_vectors, item_mask,
                       pair_chunk_size=DEFAULT_PAIR_CHUNK_SIZE):
        """Return [num_queries, num_items] mean-token MaxSim scores."""
        all_scores = []
        for start in range(0, item_vectors.shape[0], pair_chunk_size):
            docs = item_vectors[start:start + pair_chunk_size]
            doc_mask = item_mask[start:start + pair_chunk_size]
            # [B, C, query_tokens, document_tokens]; chunking bounds peak memory.
            similarity = torch.einsum("bqh,cdh->bcqd", query_vectors, docs)
            similarity = similarity.masked_fill(
                ~doc_mask[None, :, None, :], torch.finfo(similarity.dtype).min
            )
            best = similarity.max(dim=-1).values
            qmask = query_mask[:, None, :].to(best.dtype)
            scores = (best * qmask).sum(dim=-1) / qmask.sum(dim=-1).clamp_min(1)
            all_scores.append(scores * LOGIT_SCALE)
        return torch.cat(all_scores, dim=1) if all_scores else query_vectors.new_empty(
            (query_vectors.shape[0], 0)
        )

    @torch.no_grad()
    def score_candidate_groups(self, query_review_groups, candidate_texts,
                               batch_size=32, cache_dir="cache/lateinteraction",
                               use_cache=True, pair_chunk_size=DEFAULT_PAIR_CHUNK_SIZE):
        if len(query_review_groups) != len(candidate_texts):
            raise ValueError("query_review_groups and candidate_texts must have equal lengths")
        if any(len(reviews) != 5 for reviews in query_review_groups):
            raise ValueError("Each query must contain exactly five reviews")
        self.encoder.eval()
        query_texts = [" [SEP] ".join(reviews) for reviews in query_review_groups]
        unique_items = list(dict.fromkeys(x for group in candidate_texts for x in group))
        cache_hit = False
        cache_path = None
        if use_cache:
            if self._embedding_cache is None:
                self._embedding_cache = LateInteractionEmbeddingCache(self, cache_dir)
            cache_path = str(self._embedding_cache.db_path)
            cache_hit = bool(unique_items) and all(
                self._embedding_cache.connection.execute(
                    "SELECT 1 FROM embeddings WHERE text_hash=?",
                    (self._embedding_cache._hash(text),),
                ).fetchone() is not None
                for text in unique_items
            )

        # Stream query batches and candidate-item chunks. Keeping all token
        # embeddings for the full test set on GPU would require many GB.
        outputs = []
        item_chunk_size = max(16, pair_chunk_size)
        for qstart in tqdm(
            range(0, len(query_texts), batch_size),
            desc="Late Interaction query scoring",
            unit="batch",
        ):
            qbatch = query_texts[qstart:qstart + batch_size]
            query_vectors, query_masks = self._encode_padded(qbatch, batch_size=batch_size)
            for local_index, candidates in enumerate(candidate_texts[qstart:qstart + len(qbatch)]):
                if not candidates:
                    outputs.append([])
                    continue
                qv = query_vectors[local_index:local_index + 1]
                qm = query_masks[local_index:local_index + 1]
                scores = []
                for start in range(0, len(candidates), item_chunk_size):
                    chunk_texts = candidates[start:start + item_chunk_size]
                    if use_cache:
                        token_list = self._embedding_cache.get_many(
                            chunk_texts, batch_size=min(batch_size, len(chunk_texts))
                        )
                    else:
                        token_list = self.encode_tokens(
                            chunk_texts, batch_size=min(batch_size, len(chunk_texts))
                        )
                    max_doc = max(x.shape[0] for x in token_list)
                    docs = torch.zeros((len(token_list), max_doc, self.hidden), device=DEVICE)
                    masks = torch.zeros((len(token_list), max_doc), dtype=torch.bool, device=DEVICE)
                    for j, value in enumerate(token_list):
                        docs[j, :value.shape[0]] = value
                        masks[j, :value.shape[0]] = True
                    scores.extend(self._maxsim_scores(
                        qv, qm, docs, masks, pair_chunk_size=pair_chunk_size
                    )[0].float().cpu().tolist())
                outputs.append(scores)
        self.last_cache_info = {
            "item_embedding_cache_hit": cache_hit,
            "item_embedding_cache_path": cache_path,
            "num_unique_items": len(unique_items),
            "cache_representation": "variable_length_token_embeddings_fp16",
        }
        return outputs


def train_late_interaction_ltr(
    train_queries, catalog, objective="multiple_negatives", negative_strategy="in_batch",
    hard_negative_candidates=None, negatives_per_query=4, epochs=3, batch_size=32,
    learning_rate=3e-5, max_length=256, warmup_ratio=0.06, use_amp=True,
    drop_last=True, seed=42, model_name=DEFAULT_MODEL_NAME, encode_batch_size=16,
    pair_chunk_size=DEFAULT_PAIR_CHUNK_SIZE, checkpoint_dir=None,
    pointwise_pos_weight=None,
):
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    if negative_strategy not in NEGATIVE_STRATEGIES:
        raise ValueError(f"negative_strategy must be one of {NEGATIVE_STRATEGIES}, got {negative_strategy!r}")
    if negative_strategy == "bm25_hard" and hard_negative_candidates is None:
        raise ValueError("hard_negative_candidates is required for bm25_hard training.")
    if min(negatives_per_query, encode_batch_size, batch_size, epochs, pair_chunk_size) < 1:
        raise ValueError("batch_size, encode_batch_size, epochs, negatives_per_query and pair_chunk_size must be positive.")

    lookup = {item["item_id"]: get_item_text(item) for item in catalog}
    examples = [
        (q["query_id"], " [SEP] ".join(get_query_reviews(q)), q["item_id"])
        for q in train_queries if q["item_id"] in lookup
    ]
    if not examples:
        raise ValueError("No valid training examples were created.")
    steps_per_epoch = len(examples) // batch_size if drop_last else math.ceil(len(examples) / batch_size)
    if steps_per_epoch < 1:
        raise ValueError(f"Need at least one batch of size {batch_size}; got {len(examples)}.")
    total_steps = steps_per_epoch * epochs
    warmup_steps = math.ceil(total_steps * warmup_ratio)

    model = LateInteractionLTR(model_name=model_name, max_length=max_length)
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
        "architecture": "late_interaction", "objective": objective,
        "negative_strategy": negative_strategy, "num_examples": len(examples),
        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
        "warmup_steps": warmup_steps, "learning_rate": learning_rate,
        "batch_size": batch_size, "encode_batch_size": encode_batch_size,
        "pair_chunk_size": pair_chunk_size, "epochs": epochs,
        "max_length": max_length, "warmup_ratio": warmup_ratio,
        "amp_enabled": amp_enabled, "amp_dtype": str(amp_dtype) if amp_enabled else None,
        "drop_last": drop_last, "model_name": model_name,
        "negatives_per_query": negatives_per_query if negative_strategy == "bm25_hard" else None,
        "logit_scale": LOGIT_SCALE, "scoring": "mean_query_token_MaxSim",
        "encoder_training": "full_finetuning_no_projection_head",
        "pointwise_pos_weight": pointwise_pos_weight if objective == "pointwise" else None,
    }

    started = time.perf_counter()
    for epoch in range(epochs):
        shuffled = list(examples)
        random.Random(seed + epoch).shuffle(shuffled)
        rng = random.Random(seed + 10_000 + epoch)
        model.encoder.train()
        progress = tqdm(range(steps_per_epoch),
                        desc=f"lateinteraction/{objective}/{negative_strategy} epoch {epoch + 1}/{epochs}",
                        unit="step")
        for step in progress:
            batch = shuffled[step * batch_size:(step + 1) * batch_size]
            if drop_last and len(batch) < batch_size:
                continue
            _, item_texts, valid_mask, positive_mask = _build_batch_candidates(
                batch, lookup, negative_strategy, hard_negative_candidates or {},
                negatives_per_query, rng,
            )
            query_texts = [row[1] for row in batch]
            optimizer.zero_grad(set_to_none=True)
            # Explicitly leave inference_mode in case the notebook caller enabled it.
            with torch.inference_mode(False), torch.enable_grad():
                with torch.autocast(device_type=DEVICE.type, dtype=amp_dtype, enabled=amp_enabled):
                    qv, qm = model._encode_padded(query_texts, batch_size=encode_batch_size)
                    dv, dm = model._encode_padded(item_texts, batch_size=encode_batch_size)
                    logits = model._maxsim_scores(qv, qm, dv, dm, pair_chunk_size)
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
