"""Learning-to-rank Bi-Encoder with optional full Transformer fine-tuning.

By default the pretrained Transformer is frozen and only the projection head is
trained. Set train_encoder=True to fine-tune the complete Transformer as well.
"""
import random
import time
import hashlib
import sqlite3
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModel
from tqdm.auto import tqdm

from .config import DEVICE, BASE_MODEL_NAME
from .text_utils import get_item_text, get_query_reviews


ARCHITECTURES = ("biencoder",)
OBJECTIVES = ("pointwise", "pairwise", "listwise")


class BiEncoderEmbeddingCache:
    """Persistent cache for frozen Transformer CLS embeddings.

    The cache deliberately excludes the trainable projection head, allowing
    embeddings to survive new LTR head training runs. Query and item CLS
    vectors are stored separately as float16 SQLite blobs.
    """

    def __init__(self, model, cache_dir="cache/biencoder"):
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fingerprint = self._model_fingerprint()
        self.db_path = self.cache_dir / f"{self.fingerprint}.sqlite"
        self.connection = sqlite3.connect(str(self.db_path))
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                role TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                vector_dim INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                PRIMARY KEY (role, text_hash)
            )
            """
        )
        self.connection.commit()

    def _model_fingerprint(self):
        digest = hashlib.sha256()
        digest.update(str(self.model.tokenizer.name_or_path).encode("utf-8"))
        digest.update(str(self.model.max_length).encode("utf-8"))
        digest.update(str(self.model.hidden).encode("utf-8"))
        digest.update(b"biencoder_frozen_encoder_cls_only_fp16_five_review_v3")
        for name, tensor in sorted(self.model.encoder.state_dict().items()):
            digest.update(name.encode("utf-8"))
            raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
            digest.update(raw.tobytes())
        return digest.hexdigest()[:24]

    @staticmethod
    def _text_hash(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @torch.no_grad()
    def get_many(self, texts, role, batch_size=256, desc=None):
        if role not in ("query", "item"):
            raise ValueError("role must be 'query' or 'item'")
        hashes = [self._text_hash(text) for text in texts]
        found = {}

        for text_hash in set(hashes):
            row = self.connection.execute(
                "SELECT vector_dim, embedding FROM embeddings "
                "WHERE role = ? AND text_hash = ?",
                (role, text_hash),
            ).fetchone()
            if row is not None:
                vector_dim, blob = row
                array = np.frombuffer(blob, dtype=np.float16).reshape(
                    vector_dim
                ).copy()
                found[text_hash] = torch.from_numpy(array).to(
                    device=DEVICE, dtype=torch.float32
                )

        missing_by_hash = {}
        for text, text_hash in zip(texts, hashes):
            if text_hash not in found:
                missing_by_hash.setdefault(text_hash, text)
        missing = list(missing_by_hash.items())

        # Cache lookups also happen inside every LTR training batch. Keep
        # those calls silent by default; otherwise tqdm creates a fresh pair
        # of progress bars for every optimizer step. Pass desc explicitly
        # only for standalone cache warm-up / inference operations.
        if missing and desc is not None:
            print(
                f"BiEncoder {role} cache: encoding {len(missing)} new "
                f"text(s); {len(found)} already cached."
            )

        iterator = range(0, len(missing), batch_size)
        for start in tqdm(
            iterator,
            desc=desc or f"BiEncoder {role} cache",
            unit="batch",
            disable=(desc is None or not missing),
        ):
            batch = missing[start : start + batch_size]
            batch_texts = [text for _, text in batch]
            cls, _, _ = self.model._encode(batch_texts)
            vectors_cpu = cls.detach().to(
                device="cpu", dtype=torch.float16
            ).contiguous()

            for offset, (text_hash, _) in enumerate(batch):
                array = vectors_cpu[offset].numpy()
                self.connection.execute(
                    """
                    INSERT OR REPLACE INTO embeddings
                    (role, text_hash, vector_dim, embedding)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        role,
                        text_hash,
                        int(array.shape[0]),
                        sqlite3.Binary(array.tobytes()),
                    ),
                )
                found[text_hash] = vectors_cpu[offset].to(
                    device=DEVICE, dtype=torch.float32
                )
            self.connection.commit()

        if not hashes:
            return torch.empty((0, self.model.hidden), device=DEVICE)
        return torch.stack([found[text_hash] for text_hash in hashes], dim=0)

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None


class LTRModel(nn.Module):
    def __init__(
        self,
        architecture,
        model_name=BASE_MODEL_NAME,
        max_length=256,
        projection_dim=128,
        aggregation_top_n=1,
        train_encoder=False,
    ):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unsupported architecture: {architecture}")
        self.architecture = architecture
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden = self.encoder.config.hidden_size
        if not 1 <= aggregation_top_n <= 5:
            raise ValueError(f"aggregation_top_n must be between 1 and 5, got {aggregation_top_n}")
        self.aggregation_top_n = aggregation_top_n
        self.train_encoder = bool(train_encoder)
        self.projection_dim = int(projection_dim)
        if self.projection_dim <= 0:
            raise ValueError("projection_dim must be positive")

        # Preserve the historical head-only mode by default. Full fine-tuning
        # enables gradients for every Transformer parameter.
        self.encoder.requires_grad_(self.train_encoder)
        self.projection = nn.Linear(self.hidden, self.projection_dim)
        self._biencoder_cache = None

    def _encode(self, texts):
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        special_mask = tokens.pop("special_tokens_mask").to(DEVICE)
        tokens = {key: value.to(DEVICE) for key, value in tokens.items()}
        # Build an autograd graph only when the Transformer is trainable.
        if self.train_encoder:
            output = self.encoder(**tokens)
        else:
            with torch.no_grad():
                output = self.encoder(**tokens)
        content_mask = tokens["attention_mask"].bool() & ~special_mask.bool()
        return output.last_hidden_state[:, 0, :], output.last_hidden_state, content_mask

    def score_pairs(self, query_review_groups, item_texts, aggregation_top_n=None):
        """Score pairs using cached frozen CLS vectors and a trainable projection."""
        if len(query_review_groups) != len(item_texts):
            raise ValueError("query_review_groups and item_texts must have equal lengths")
        if any(len(reviews) != 5 for reviews in query_review_groups):
            raise ValueError("Each query must contain exactly five reviews")
        unique_reviews = list(dict.fromkeys(
            review for reviews in query_review_groups for review in reviews
        ))
        unique_items = list(dict.fromkeys(item_texts))
        review_to_index = {text: i for i, text in enumerate(unique_reviews)}
        item_to_index = {text: i for i, text in enumerate(unique_items)}

        # Cache base CLS vectors only when the Transformer is frozen. With
        # full fine-tuning, encoder weights change after every optimizer step,
        # so caching would silently make later batches use stale representations.
        if self.train_encoder or self._biencoder_cache is None:
            qcls, _, _ = self._encode(unique_reviews)
            icls, _, _ = self._encode(unique_items)
        else:
            qcls = self._biencoder_cache.get_many(
                unique_reviews, role="query"
            )
            icls = self._biencoder_cache.get_many(
                unique_items, role="item"
            )
        qvec = nn.functional.normalize(self.projection(qcls), p=2, dim=-1)
        ivec = nn.functional.normalize(self.projection(icls), p=2, dim=-1)
        query_indices = torch.tensor(
            [[review_to_index[text] for text in reviews] for reviews in query_review_groups],
            dtype=torch.long, device=DEVICE,
        )
        item_indices = torch.tensor(
            [item_to_index[text] for text in item_texts], dtype=torch.long, device=DEVICE
        )
        selected_queries = qvec.index_select(0, query_indices.reshape(-1)).view(
            len(item_texts), 5, -1
        )
        selected_items = ivec.index_select(0, item_indices)
        review_scores = (selected_queries * selected_items.unsqueeze(1)).sum(-1)
        top_n = self.aggregation_top_n if aggregation_top_n is None else aggregation_top_n
        if not 1 <= top_n <= 5:
            raise ValueError(f"aggregation_top_n must be between 1 and 5, got {top_n}")
        return torch.topk(review_scores, k=top_n, dim=1).values.mean(dim=1)

    @torch.no_grad()
    def _score_biencoder_candidate_groups(
        self, query_review_groups, candidate_texts, batch_size=256, desc=None,
        use_cache=True, cache_dir="cache/biencoder", aggregation_top_n=None,
    ):
        """Score candidates by each item's top-N review similarity mean."""
        self.eval()
        if len(query_review_groups) != len(candidate_texts):
            raise ValueError("query_review_groups and candidate_texts must have equal lengths")
        if any(len(reviews) != 5 for reviews in query_review_groups):
            raise ValueError("Each query must contain exactly five reviews")
        unique_items = list(dict.fromkeys(
            item for items in candidate_texts for item in items
        ))
        item_to_index = {item: index for index, item in enumerate(unique_items)}
        flat_reviews = [review for group in query_review_groups for review in group]

        if use_cache:
            if self._biencoder_cache is None:
                self._biencoder_cache = BiEncoderEmbeddingCache(self, cache_dir=cache_dir)
            query_cls = self._biencoder_cache.get_many(
                flat_reviews, role="query", batch_size=batch_size,
                desc="BiEncoder review cache",
            )
            item_cls = self._biencoder_cache.get_many(
                unique_items, role="item", batch_size=batch_size,
                desc="BiEncoder item cache",
            )
            query_vectors = nn.functional.normalize(
                self.projection(query_cls), p=2, dim=-1
            ).view(len(query_review_groups), 5, -1)
            item_vectors = nn.functional.normalize(
                self.projection(item_cls), p=2, dim=-1
            )
        else:
            def encode_cls(texts, label):
                chunks = []
                for start in tqdm(
                    range(0, len(texts), batch_size),
                    desc=label, unit="batch", disable=desc is None,
                ):
                    cls, _, _ = self._encode(texts[start : start + batch_size])
                    chunks.append(nn.functional.normalize(
                        self.projection(cls), p=2, dim=-1
                    ))
                if not chunks:
                    return torch.empty((0, self.projection_dim), device=DEVICE)
                return torch.cat(chunks, dim=0)

            query_vectors = encode_cls(
                flat_reviews, "Bi-Encoder review encoding"
            ).view(len(query_review_groups), 5, -1)
            item_vectors = encode_cls(unique_items, "Bi-Encoder item encoding")

        results = []
        for review_vectors, items in zip(query_vectors, candidate_texts):
            if not items:
                results.append([])
                continue
            indices = torch.tensor(
                [item_to_index[item] for item in items],
                dtype=torch.long, device=DEVICE,
            )
            candidate_vectors = item_vectors.index_select(0, indices)
            review_scores = candidate_vectors @ review_vectors.T
            top_n = self.aggregation_top_n if aggregation_top_n is None else aggregation_top_n
            if not 1 <= top_n <= 5:
                raise ValueError(f"aggregation_top_n must be between 1 and 5, got {top_n}")
            results.append(
                torch.topk(review_scores, k=top_n, dim=1).values.mean(dim=1).float().cpu().tolist()
            )
        return results

    @torch.no_grad()
    def score_candidate_groups(
        self, query_review_groups, candidate_texts, batch_size=64, desc=None,
        use_cache=True, cache_dir="cache", aggregation_top_n=None,
    ):
        """Score groups using cached CLS vectors and top-N review aggregation."""
        if len(query_review_groups) != len(candidate_texts):
            raise ValueError("query_review_groups and candidate_texts must have equal lengths")
        self.eval()
        return self._score_biencoder_candidate_groups(
            query_review_groups, candidate_texts, batch_size=batch_size, desc=desc,
            use_cache=use_cache, cache_dir=str(Path(cache_dir) / "biencoder"),
            aggregation_top_n=aggregation_top_n,
        )

    @torch.no_grad()
    def score_candidates(self, query_reviews, item_texts, batch_size=32):
        self.eval()
        scores = []
        for start in range(0, len(item_texts), batch_size):
            chunk = item_texts[start : start + batch_size]
            query_batch = [query_reviews] * len(chunk)
            batch_scores = self.score_pairs(query_batch, chunk)
            scores.extend(batch_scores.float().cpu().tolist())
        return scores


class _LTRDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def _sample_examples(train_queries, catalog, negatives=4, seed=42, hard_negative_candidates=None):
    rng = random.Random(seed)
    lookup = {item["item_id"]: get_item_text(item) for item in catalog}
    item_ids = list(lookup)
    examples = []
    for query in train_queries:
        positive_id = query["item_id"]
        if positive_id not in lookup:
            continue
        hard_pool = list(dict.fromkeys(
            item_id
            for item_id in (hard_negative_candidates or {}).get(query["query_id"], [])
            if item_id != positive_id and item_id in lookup
        ))
        target_negatives = min(negatives, len(item_ids) - 1)
        negative_ids = rng.sample(
            hard_pool, min(target_negatives, len(hard_pool))
        )
        seen = {positive_id, *negative_ids}
        while len(negative_ids) < target_negatives:
            item_id = rng.choice(item_ids)
            if item_id not in seen:
                seen.add(item_id)
                negative_ids.append(item_id)
        examples.append(
            (
                get_query_reviews(query),
                lookup[positive_id],
                [lookup[item_id] for item_id in negative_ids],
            )
        )
    return examples


def _objective_loss(scores, objective):
    if objective == "pointwise":
        labels = torch.zeros_like(scores)
        labels[:, 0] = 1
        return nn.functional.binary_cross_entropy_with_logits(scores, labels)
    if objective == "pairwise":
        return nn.functional.softplus(scores[:, 1:] - scores[:, :1]).mean()
    if objective == "listwise":
        labels = torch.zeros(scores.shape[0], dtype=torch.long, device=scores.device)
        return nn.functional.cross_entropy(scores, labels)
    raise ValueError(f"Unsupported objective: {objective}")


def train_ltr(
    architecture,
    objective,
    train_queries,
    catalog,
    model_name=BASE_MODEL_NAME,
    negatives=4,
    epochs=1,
    batch_size=8,
    learning_rate=2e-5,
    max_length=256,
    seed=42,
    hard_negative_candidates=None,
    projection_dim=128,
    aggregation_top_n=1,
    embedding_cache_dir="cache/biencoder",
    train_encoder=False,
    encoder_learning_rate=2e-5,
):
    if architecture != "biencoder":
        raise ValueError(f"Only 'biencoder' is currently supported, got: {architecture!r}")
    if objective not in OBJECTIVES:
        raise ValueError(f"Unsupported objective: {objective}")
    examples = _sample_examples(train_queries, catalog, negatives, seed, hard_negative_candidates)
    if not examples:
        raise ValueError("No valid training examples were created")

    model = LTRModel(
        architecture=architecture,
        model_name=model_name,
        max_length=max_length,
        projection_dim=projection_dim,
        aggregation_top_n=aggregation_top_n,
        train_encoder=train_encoder,
    ).to(DEVICE)
    if train_encoder:
        # Encoder embeddings change during optimization; do not attach a cache.
        model._biencoder_cache = None
        optimizer = torch.optim.AdamW(
            [
                {"params": model.encoder.parameters(), "lr": encoder_learning_rate},
                {"params": model.projection.parameters(), "lr": learning_rate},
            ]
        )
    else:
        # Frozen encoder outputs are invariant, so safely reuse persistent CLS
        # vectors across batches, epochs, and later inference.
        model._biencoder_cache = BiEncoderEmbeddingCache(
            model, cache_dir=embedding_cache_dir
        )
        optimizer = torch.optim.AdamW(
            model.projection.parameters(), lr=learning_rate
        )
    started = time.perf_counter()

    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(examples)
        model.train()
        # Keep dropout disabled only in head-only mode. In full fine-tuning,
        # the Transformer follows training mode and receives gradients.
        if not model.train_encoder:
            model.encoder.eval()
        batches = range(0, len(examples), batch_size)
        progress = tqdm(
            batches,
            desc=f"Epoch {epoch + 1}/{epochs}",
            unit="batch",
        )

        for start in progress:
            batch = examples[start : start + batch_size]
            query_review_groups, item_texts = [], []
            group_size = 1 + len(batch[0][2])
            for query_reviews, positive_text, negative_texts in batch:
                query_review_groups.extend([query_reviews] * (1 + len(negative_texts)))
                item_texts.extend([positive_text] + negative_texts)

            # Explicitly re-enable autograd in case the caller notebook is inside
            # a no-grad context. Training forward/backward must build a graph.
            # enable_grad alone does not override inference_mode, which can disable
            # autograd graph construction even when parameters require gradients.
            with torch.inference_mode(False), torch.enable_grad():
                scores = model.score_pairs(query_review_groups, item_texts).view(len(batch), group_size)
                loss = _objective_loss(scores, objective)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            progress.set_postfix(loss=f"{loss.item():.4f}")

    return model, round(time.perf_counter() - started, 3)
