"""Trainable token-level Late Interaction (ColBERT-style) reranker.

The model learns token representations with a MaxSim ranking objective over
BM25 hard-negative candidates. Training never reuses stale item embeddings;
after training, item token vectors are cached under a fingerprint of the
fine-tuned encoder and projection weights.
"""
import hashlib
import random
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from .config import DEVICE, BASE_MODEL_NAME
from .ltr import OBJECTIVES, _objective_loss, _sample_examples
from .text_utils import get_query_reviews


class LateInteractionLTRModel(nn.Module):
    def __init__(
        self,
        model_name=BASE_MODEL_NAME,
        max_length=128,
        projection_dim=128,
        aggregation_top_n=1,
        train_encoder=True,
        cache_dir="cache/late_interaction_ltr",
    ):
        super().__init__()
        if not 1 <= aggregation_top_n <= 5:
            raise ValueError("aggregation_top_n must be between 1 and 5")
        if projection_dim <= 0:
            raise ValueError("projection_dim must be positive")
        self.model_name = model_name
        self.max_length = int(max_length)
        self.aggregation_top_n = int(aggregation_top_n)
        self.train_encoder = bool(train_encoder)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_size = int(self.encoder.config.hidden_size)
        self.projection_dim = int(projection_dim)
        self.projection = nn.Linear(self.hidden_size, self.projection_dim, bias=False)
        self.encoder.requires_grad_(self.train_encoder)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.connection = None
        self._cache_fingerprint = None

    def _tokenize(self, texts):
        encoded = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length,
            return_tensors="pt", return_special_tokens_mask=True,
        )
        special = encoded.pop("special_tokens_mask").to(DEVICE).bool()
        encoded = {key: value.to(DEVICE) for key, value in encoded.items()}
        mask = encoded["attention_mask"].bool() & ~special
        return encoded, mask

    def _encode_batches(self, texts, batch_size=16):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded, mask = self._tokenize(batch)
            if self.train_encoder and self.training:
                hidden = self.encoder(**encoded).last_hidden_state
            else:
                with torch.no_grad():
                    hidden = self.encoder(**encoded).last_hidden_state
            projected = nn.functional.normalize(self.projection(hidden).float(), p=2, dim=-1)
            for row in range(projected.shape[0]):
                token_vectors = projected[row][mask[row]]
                if token_vectors.shape[0] == 0:
                    token_vectors = projected[row][encoded["attention_mask"][row].bool()]
                vectors.append(token_vectors)
        return vectors

    @staticmethod
    def _maxsim(query_tokens, item_tokens):
        return (query_tokens @ item_tokens.T).max(dim=1).values.mean()

    def score_pairs(self, query_review_groups, item_texts, encode_batch_size=16):
        if len(query_review_groups) != len(item_texts):
            raise ValueError("query_review_groups and item_texts must have equal lengths")
        if any(len(reviews) != 5 for reviews in query_review_groups):
            raise ValueError("Each query must contain exactly five reviews")
        unique_reviews = list(dict.fromkeys(
            review for reviews in query_review_groups for review in reviews
        ))
        unique_items = list(dict.fromkeys(item_texts))
        review_vectors = self._encode_batches(unique_reviews, encode_batch_size)
        item_vectors = self._encode_batches(unique_items, encode_batch_size)
        review_index = {text: i for i, text in enumerate(unique_reviews)}
        item_index = {text: i for i, text in enumerate(unique_items)}
        results = []
        for reviews, item_text in zip(query_review_groups, item_texts):
            item_tokens = item_vectors[item_index[item_text]]
            per_review = torch.stack([
                self._maxsim(review_vectors[review_index[review]], item_tokens)
                for review in reviews
            ])
            n = self.aggregation_top_n
            results.append(torch.topk(per_review, k=n).values.mean())
        return torch.stack(results)

    def _fingerprint(self):
        digest = hashlib.sha256()
        digest.update(self.model_name.encode("utf-8"))
        digest.update(str(self.max_length).encode("utf-8"))
        digest.update(str(self.projection_dim).encode("utf-8"))
        digest.update(b"late_interaction_ltr_projected_tokens_v1")
        for name, tensor in sorted(self.state_dict().items()):
            digest.update(name.encode("utf-8"))
            digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()[:24]

    def _open_cache(self):
        # Model weights are fixed once inference/cache preparation begins.
        # Compute the expensive weight fingerprint only when opening the cache.
        if self.connection is not None:
            return
        fingerprint = self._fingerprint()
        self.close_cache()
        self._cache_fingerprint = fingerprint
        db_path = self.cache_dir / f"{fingerprint}.sqlite"
        self.connection = sqlite3.connect(str(db_path))
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS item_embeddings (
                text_hash TEXT PRIMARY KEY,
                token_count INTEGER NOT NULL,
                vector_dim INTEGER NOT NULL,
                embedding BLOB NOT NULL
            )"""
        )
        self.connection.commit()

    @staticmethod
    def _hash_text(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @torch.no_grad()
    def _get_cached_item_vectors(self, texts, batch_size=16, progress_desc=None):
        self._open_cache()
        hashes = [self._hash_text(text) for text in texts]
        found = {}
        for key in set(hashes):
            row = self.connection.execute(
                "SELECT token_count, vector_dim, embedding FROM item_embeddings WHERE text_hash=?",
                (key,),
            ).fetchone()
            if row:
                count, dim, blob = row
                arr = np.frombuffer(blob, dtype=np.float16).reshape(count, dim).copy()
                found[key] = torch.from_numpy(arr).to(DEVICE, dtype=torch.float32)
        missing_by_hash = {}
        for text, key in zip(texts, hashes):
            if key not in found:
                missing_by_hash.setdefault(key, text)
        missing = list(missing_by_hash.items())
        starts = range(0, len(missing), batch_size)
        if progress_desc and missing:
            starts = tqdm(starts, total=(len(missing) + batch_size - 1) // batch_size,
                          desc=progress_desc, unit="batch")
        was_training = self.training
        self.eval()
        for start in starts:
            batch = missing[start:start + batch_size]
            vectors = self._encode_batches([text for _, text in batch], batch_size=batch_size)
            for (key, _), vector in zip(batch, vectors):
                arr = vector.detach().cpu().numpy().astype(np.float16)
                self.connection.execute(
                    "INSERT OR REPLACE INTO item_embeddings VALUES (?, ?, ?, ?)",
                    (key, int(arr.shape[0]), int(arr.shape[1]), sqlite3.Binary(arr.tobytes())),
                )
                found[key] = vector
            self.connection.commit()
        if was_training:
            self.train()
        return [found[key] for key in hashes]

    @torch.no_grad()
    def prepare_item_cache(self, item_texts, batch_size=16,
                           desc="Precomputing fine-tuned Late Interaction item embeddings"):
        item_texts = list(item_texts)
        self._open_cache()
        before = self.connection.execute(
            "SELECT COUNT(*) FROM item_embeddings"
        ).fetchone()[0]

        # Keep only one small chunk of token vectors in memory at a time.
        for start in tqdm(
            range(0, len(item_texts), batch_size),
            desc=desc,
            unit="batch",
        ):
            self._get_cached_item_vectors(
                item_texts[start : start + batch_size],
                batch_size=batch_size,
            )

        after = self.connection.execute(
            "SELECT COUNT(*) FROM item_embeddings"
        ).fetchone()[0]
        return max(after - before, 0)

    @torch.no_grad()
    def score_candidate_groups(
        self, query_review_groups, candidate_texts, batch_size=16,
        desc="Fine-tuned Late Interaction scoring",
    ):
        if len(query_review_groups) != len(candidate_texts):
            raise ValueError("query_review_groups and candidate_texts must have equal lengths")
        self.eval()
        output = []
        for start in tqdm(range(0, len(query_review_groups), batch_size),
                          desc=desc, unit="query batch"):
            qgroups = query_review_groups[start:start + batch_size]
            cgroups = candidate_texts[start:start + batch_size]
            flat_reviews = list(dict.fromkeys(r for group in qgroups for r in group))
            unique_items = list(dict.fromkeys(item for group in cgroups for item in group))
            q_vectors = self._encode_batches(flat_reviews, batch_size=32)
            item_vectors = self._get_cached_item_vectors(unique_items, batch_size=32)
            q_index = {text: i for i, text in enumerate(flat_reviews)}
            item_index = {text: i for i, text in enumerate(unique_items)}
            for reviews, items in zip(qgroups, cgroups):
                row_scores = []
                for item in items:
                    item_tokens = item_vectors[item_index[item]]
                    review_scores = torch.stack([
                        self._maxsim(q_vectors[q_index[review]], item_tokens)
                        for review in reviews
                    ])
                    row_scores.append(torch.topk(
                        review_scores, k=self.aggregation_top_n
                    ).values.mean().item())
                output.append(row_scores)
        return output

    def close_cache(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        self._cache_fingerprint = None


def train_late_interaction_ltr(
    train_queries, catalog, hard_negative_candidates=None,
    model_name=BASE_MODEL_NAME, objective="pairwise", negatives=4,
    epochs=2, batch_size=4, learning_rate=1e-4,
    encoder_learning_rate=2e-5, max_length=128, projection_dim=128,
    aggregation_top_n=1, train_encoder=True, seed=42,
    cache_dir="cache/late_interaction_ltr",
):
    if objective not in OBJECTIVES:
        raise ValueError(f"Unsupported objective: {objective}")
    if negatives < 1:
        raise ValueError("negatives must be at least 1 for ranking objectives")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if learning_rate <= 0 or (train_encoder and encoder_learning_rate <= 0):
        raise ValueError("Learning rates must be positive")

    examples = _sample_examples(
        train_queries, catalog, negatives, seed, hard_negative_candidates
    )
    if not examples:
        raise ValueError("No valid Late Interaction training examples were created")
    model = LateInteractionLTRModel(
        model_name=model_name, max_length=max_length,
        projection_dim=projection_dim, aggregation_top_n=aggregation_top_n,
        train_encoder=train_encoder, cache_dir=cache_dir,
    ).to(DEVICE)
    if train_encoder:
        groups = [
            {"params": model.encoder.parameters(), "lr": encoder_learning_rate},
            {"params": model.projection.parameters(), "lr": learning_rate},
        ]
    else:
        groups = [{"params": model.projection.parameters(), "lr": learning_rate}]
    optimizer = torch.optim.AdamW(groups)
    started = time.perf_counter()

    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(examples)
        model.train()
        if not train_encoder:
            model.encoder.eval()
        progress = tqdm(range(0, len(examples), batch_size),
                        desc=f"Late Interaction epoch {epoch + 1}/{epochs}",
                        unit="batch")
        for start in progress:
            batch = examples[start:start + batch_size]
            query_groups, item_texts = [], []
            group_size = 1 + len(batch[0][2])
            for reviews, positive, negatives_text in batch:
                query_groups.extend([reviews] * (1 + len(negatives_text)))
                item_texts.extend([positive] + negatives_text)
            with torch.inference_mode(False), torch.enable_grad():
                scores = model.score_pairs(query_groups, item_texts).view(len(batch), group_size)
                loss = _objective_loss(scores, objective)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
            progress.set_postfix(loss=f"{loss.item():.4f}")
    model.eval()
    return model, round(time.perf_counter() - started, 3)
