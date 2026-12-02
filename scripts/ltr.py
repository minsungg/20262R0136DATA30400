"""Learning-to-rank models with frozen pretrained encoders and trainable heads.

Encoder outputs are stable and can be cached; architecture-specific heads are
trained for ranking. Late Interaction caches raw item token representations.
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
from .text_utils import get_item_text, get_query_text


ARCHITECTURES = ("biencoder", "crossencoder", "lateinteraction")
OBJECTIVES = ("pointwise", "pairwise", "listwise")


class LateInteractionItemCache:
    """Persistent cache for normalized item token embeddings.

    The cache is scoped to the exact trained encoder weights and max sequence
    length. Query token embeddings are always computed at inference time.
    """

    def __init__(self, model, cache_dir="cache/lateinteraction"):
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fingerprint = self._model_fingerprint()
        self.db_path = self.cache_dir / f"{self.fingerprint}.sqlite"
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

    def _model_fingerprint(self):
        digest = hashlib.sha256()
        digest.update(str(self.model.tokenizer.name_or_path).encode("utf-8"))
        digest.update(str(self.model.max_length).encode("utf-8"))
        digest.update(b"raw_encoder_token_states_v2")

        # Hash encoder weights, not the unused ranking head.
        for name, tensor in sorted(self.model.encoder.state_dict().items()):
            digest.update(name.encode("utf-8"))
            raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
            digest.update(raw.tobytes())

        return digest.hexdigest()[:24]

    @staticmethod
    def _text_hash(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @torch.no_grad()
    def get_many(self, item_texts, batch_size=32):
        """Return normalized content-token vectors aligned with item_texts."""
        hashes = [self._text_hash(text) for text in item_texts]
        found = {}

        for text_hash in set(hashes):
            row = self.connection.execute(
                "SELECT token_count, hidden_size, embedding "
                "FROM item_embeddings WHERE text_hash = ?",
                (text_hash,),
            ).fetchone()
            if row is not None:
                token_count, hidden_size, blob = row
                array = np.frombuffer(blob, dtype=np.float16).reshape(
                    token_count, hidden_size
                ).copy()
                found[text_hash] = torch.from_numpy(array).to(
                    device=DEVICE, dtype=torch.float32
                )

        missing_by_hash = {}
        for text, text_hash in zip(item_texts, hashes):
            if text_hash not in found:
                missing_by_hash.setdefault(text_hash, text)

        missing = list(missing_by_hash.items())
        if missing:
            print(
                f"Late Interaction cache: encoding {len(missing)} "
                f"new item(s); {len(found)} already cached."
            )

        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            batch_texts = [text for _, text in batch]

            _, token_states, content_mask = self.model._encode(batch_texts)
            for offset, (text_hash, _) in enumerate(batch):
                vectors = token_states[offset][content_mask[offset]]
                vectors_cpu = vectors.detach().to(
                    device="cpu", dtype=torch.float16
                ).contiguous()

                array = vectors_cpu.numpy()
                self.connection.execute(
                    """
                    INSERT OR REPLACE INTO item_embeddings
                    (text_hash, token_count, hidden_size, embedding)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        text_hash,
                        int(array.shape[0]),
                        int(array.shape[1]),
                        sqlite3.Binary(array.tobytes()),
                    ),
                )
                found[text_hash] = vectors_cpu.to(
                    device=DEVICE, dtype=torch.float32
                )

            self.connection.commit()

        return [found[text_hash] for text_hash in hashes]

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None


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
        digest.update(b"biencoder_frozen_encoder_cls_fp16_v1")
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

        if missing:
            print(
                f"BiEncoder {role} cache: encoding {len(missing)} new "
                f"text(s); {len(found)} already cached."
            )

        iterator = range(0, len(missing), batch_size)
        for start in tqdm(
            iterator,
            desc=desc or f"BiEncoder {role} cache",
            unit="batch",
            disable=desc is None,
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
        head_hidden_dim=128,
        head_dropout=0.1,
        head_activation="gelu",
    ):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unsupported architecture: {architecture}")
        self.architecture = architecture
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden = self.encoder.config.hidden_size
        self.projection_dim = int(projection_dim)
        self.head_hidden_dim = int(head_hidden_dim)
        self.head_dropout = float(head_dropout)
        self.head_activation = str(head_activation).lower()
        if self.projection_dim <= 0 or self.head_hidden_dim <= 0:
            raise ValueError("projection_dim and head_hidden_dim must be positive")
        if not 0.0 <= self.head_dropout < 1.0:
            raise ValueError("head_dropout must be in [0, 1)")
        activations = {
            "gelu": nn.GELU,
            "relu": nn.ReLU,
            "silu": nn.SiLU,
        }
        if self.head_activation not in activations:
            raise ValueError(
                f"Unsupported head_activation: {head_activation!r}; "
                f"choose from {', '.join(activations)}"
            )
        activation = activations[self.head_activation]

        # Freeze the pretrained Transformer; train only the architecture-specific MLP.
        self.encoder.requires_grad_(False)
        if architecture in ("biencoder", "lateinteraction"):
            self.projection = nn.Sequential(
                nn.Linear(self.hidden, self.head_hidden_dim),
                activation(),
                nn.Dropout(self.head_dropout),
                nn.Linear(self.head_hidden_dim, self.projection_dim),
            )
            self.head = None
        else:
            self.projection = None
            self.head = nn.Sequential(
                nn.Linear(self.hidden, self.head_hidden_dim),
                activation(),
                nn.Dropout(self.head_dropout),
                nn.Linear(self.head_hidden_dim, 1),
            )
        self._lateinteraction_cache = None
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
        # All architectures use fixed encoder representations.
        with torch.no_grad():
            output = self.encoder(**tokens)
        content_mask = tokens["attention_mask"].bool() & ~special_mask.bool()
        return output.last_hidden_state[:, 0, :], output.last_hidden_state, content_mask

    def score_pairs(self, query_texts, item_texts):
        if len(query_texts) != len(item_texts):
            raise ValueError("query_texts and item_texts must have the same length")

        if self.architecture == "crossencoder":
            tokens = self.tokenizer(
                query_texts,
                item_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokens = {key: value.to(DEVICE) for key, value in tokens.items()}
            with torch.no_grad():
                cls = self.encoder(**tokens).last_hidden_state[:, 0, :]
            return self.head(cls).squeeze(-1)

        qcls, qtokens, qmask = self._encode(query_texts)
        icls, itokens, imask = self._encode(item_texts)

        if self.architecture == "biencoder":
            qvec = self.projection(qcls)
            ivec = self.projection(icls)
            return (
                nn.functional.normalize(qvec, dim=-1)
                * nn.functional.normalize(ivec, dim=-1)
            ).sum(-1)

        # ColBERT-style MaxSim with a trainable shared token projection.
        # Special tokens and padding are excluded.
        qvectors = nn.functional.normalize(self.projection(qtokens), dim=-1)
        ivectors = nn.functional.normalize(self.projection(itokens), dim=-1)
        similarity = torch.einsum("bqh,bth->bqt", qvectors, ivectors)
        similarity = similarity.masked_fill(~imask.unsqueeze(1), -1e4)
        max_similarity = similarity.max(dim=-1).values
        max_similarity = max_similarity.masked_fill(~qmask, 0.0)
        return max_similarity.sum(dim=-1) / qmask.sum(dim=-1).clamp(min=1)

    @torch.no_grad()
    def _score_lateinteraction_candidate_groups(
        self, query_texts, candidate_texts, batch_size=64, desc=None,
        cache_dir="cache/lateinteraction",
    ):
        """Score candidate groups while encoding each query only once.

        Query token states are computed once per query batch. Item token states
        are loaded from the persistent cache, and MaxSim is evaluated in
        bounded pair batches to limit device memory use.
        """
        self.eval()
        if self._lateinteraction_cache is None:
            self._lateinteraction_cache = LateInteractionItemCache(
                self, cache_dir=cache_dir
            )

        if len(query_texts) != len(candidate_texts):
            raise ValueError("query_texts and candidate_texts must have equal lengths")

        results = [[] for _ in query_texts]
        query_batch_size = max(1, int(batch_size))
        pair_batch_size = max(1, int(batch_size))

        for group_start in tqdm(
            range(0, len(query_texts), query_batch_size),
            desc=desc or "Late Interaction scoring",
            unit="query batch",
            disable=desc is None,
        ):
            group_end = min(group_start + query_batch_size, len(query_texts))
            batch_queries = query_texts[group_start:group_end]
            batch_candidates = candidate_texts[group_start:group_end]

            # Encode each distinct query once, even if duplicate query strings
            # occur in the same batch.
            unique_queries = list(dict.fromkeys(batch_queries))
            query_to_index = {
                text: index for index, text in enumerate(unique_queries)
            }
            _, query_states, query_mask = self._encode(unique_queries)
            query_vectors = nn.functional.normalize(
                self.projection(query_states), p=2, dim=-1
            )

            flat_items = []
            pair_query_indices = []
            group_offsets = []
            cursor = 0
            for query_text, items in zip(batch_queries, batch_candidates):
                start_offset = cursor
                flat_items.extend(items)
                pair_query_indices.extend(
                    [query_to_index[query_text]] * len(items)
                )
                cursor += len(items)
                group_offsets.append((start_offset, cursor))

            if not flat_items:
                continue

            # get_many deduplicates item texts internally and encodes only
            # cache misses. It returns raw, unprojected Transformer token states.
            item_vectors = self._lateinteraction_cache.get_many(
                flat_items, batch_size=pair_batch_size
            )

            pair_scores = []
            for pair_start in range(0, len(flat_items), pair_batch_size):
                pair_end = min(pair_start + pair_batch_size, len(flat_items))
                local_query_indices = torch.tensor(
                    pair_query_indices[pair_start:pair_end],
                    dtype=torch.long,
                    device=DEVICE,
                )
                batch_query_vectors = query_vectors.index_select(
                    0, local_query_indices
                )
                batch_query_mask = query_mask.index_select(
                    0, local_query_indices
                )

                batch_item_vectors = [
                    nn.functional.normalize(
                        self.projection(vectors), p=2, dim=-1
                    )
                    for vectors in item_vectors[pair_start:pair_end]
                ]
                max_doc_len = max(
                    1, max(vectors.shape[0] for vectors in batch_item_vectors)
                )
                batch_docs = torch.zeros(
                    (
                        len(batch_item_vectors),
                        max_doc_len,
                        self.projection_dim,
                    ),
                    dtype=batch_query_vectors.dtype,
                    device=DEVICE,
                )
                doc_mask = torch.zeros(
                    (len(batch_item_vectors), max_doc_len),
                    dtype=torch.bool,
                    device=DEVICE,
                )

                for index, vectors in enumerate(batch_item_vectors):
                    length = vectors.shape[0]
                    if length:
                        batch_docs[index, :length] = vectors
                        doc_mask[index, :length] = True

                similarity = torch.einsum(
                    "bqh,bth->bqt", batch_query_vectors, batch_docs
                )
                similarity = similarity.masked_fill(
                    ~doc_mask.unsqueeze(1), -1e4
                )
                max_similarity = similarity.max(dim=-1).values
                max_similarity = max_similarity.masked_fill(
                    ~batch_query_mask, 0.0
                )
                scores = max_similarity.sum(dim=-1) / batch_query_mask.sum(
                    dim=-1
                ).clamp(min=1)
                pair_scores.extend(scores.float().cpu().tolist())

            for local_index, (start_offset, end_offset) in enumerate(group_offsets):
                results[group_start + local_index] = pair_scores[
                    start_offset:end_offset
                ]

        return results

    @torch.no_grad()
    def _score_biencoder_candidate_groups(
        self, query_texts, candidate_texts, batch_size=256, desc=None,
        use_cache=True, cache_dir="cache/biencoder",
    ):
        """Score groups with persistent query/item embedding caches."""
        self.eval()
        if len(query_texts) != len(candidate_texts):
            raise ValueError("query_texts and candidate_texts must have equal lengths")

        unique_items = list(dict.fromkeys(
            item for items in candidate_texts for item in items
        ))
        item_to_index = {text: index for index, text in enumerate(unique_items)}

        if use_cache:
            if self._biencoder_cache is None:
                self._biencoder_cache = BiEncoderEmbeddingCache(
                    self, cache_dir=cache_dir
                )
            query_cls = self._biencoder_cache.get_many(
                query_texts, role="query", batch_size=batch_size,
                desc="BiEncoder query cache",
            )
            item_cls = self._biencoder_cache.get_many(
                unique_items, role="item", batch_size=batch_size,
                desc="BiEncoder item cache",
            )
            # Apply the current trainable head after loading stable encoder CLS vectors.
            query_vectors = nn.functional.normalize(
                self.projection(query_cls), p=2, dim=-1
            )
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

            query_vectors = encode_cls(query_texts, "Bi-Encoder query encoding")
            item_vectors = encode_cls(unique_items, "Bi-Encoder item encoding")

        results = []
        for query_vector, items in zip(query_vectors, candidate_texts):
            indices = torch.tensor(
                [item_to_index[item] for item in items],
                dtype=torch.long,
                device=DEVICE,
            )
            if indices.numel() == 0:
                results.append([])
                continue
            scores = item_vectors.index_select(0, indices) @ query_vector
            results.append(scores.float().cpu().tolist())
        return results

    @torch.no_grad()
    def score_candidate_groups(
        self, query_texts, candidate_texts, batch_size=64, desc=None,
        use_cache=True, cache_dir="cache",
    ):
        """Score many query-candidate groups using globally batched pair inference.

        Args:
            query_texts: one query string per group.
            candidate_texts: list of item-text lists, one per query.
            batch_size: number of query-item pairs per forward pass.
        Returns:
            A list of score lists aligned with candidate_texts.
        """
        if len(query_texts) != len(candidate_texts):
            raise ValueError("query_texts and candidate_texts must have equal lengths")
        self.eval()
        if self.architecture == "biencoder":
            return self._score_biencoder_candidate_groups(
                query_texts, candidate_texts, batch_size=batch_size, desc=desc,
                use_cache=use_cache, cache_dir=str(Path(cache_dir) / "biencoder"),
            )
        if self.architecture == "lateinteraction" and use_cache:
            return self._score_lateinteraction_candidate_groups(
                query_texts, candidate_texts, batch_size=batch_size,
                desc=desc, cache_dir=str(Path(cache_dir) / "lateinteraction"),
            )
        offsets, flat_queries, flat_items = [], [], []
        cursor = 0
        for query_text, items in zip(query_texts, candidate_texts):
            offsets.append((cursor, cursor + len(items)))
            cursor += len(items)
            flat_queries.extend([query_text] * len(items))
            flat_items.extend(items)

        all_scores = []
        for start in tqdm(range(0, len(flat_items), batch_size), desc=desc, unit="pair batch", disable=desc is None):
            end = min(start + batch_size, len(flat_items))
            scores = self.score_pairs(flat_queries[start:end], flat_items[start:end])
            all_scores.extend(scores.float().cpu().tolist())

        return [all_scores[start:end] for start, end in offsets]

    @torch.no_grad()
    def score_candidates(self, query_text, item_texts, batch_size=32):
        self.eval()
        scores = []
        for start in range(0, len(item_texts), batch_size):
            chunk = item_texts[start : start + batch_size]
            query_batch = [query_text] * len(chunk)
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
                get_query_text(query),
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
    head_hidden_dim=128,
    head_dropout=0.1,
    head_activation="gelu",
):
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
        head_hidden_dim=head_hidden_dim,
        head_dropout=head_dropout,
        head_activation=head_activation,
    ).to(DEVICE)
    # Every architecture freezes the pretrained Transformer.
    # Bi-Encoder / Late Interaction train projection heads; Cross-Encoder
    # trains its scalar scoring head.
    model.encoder.requires_grad_(False)
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=learning_rate)
    started = time.perf_counter()

    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(examples)
        model.train()
        # model.train() recursively toggles submodules; restore eval on the
        # frozen encoder so its dropout remains disabled for all architectures.
        model.encoder.eval()
        batches = range(0, len(examples), batch_size)
        progress = tqdm(
            batches,
            desc=f"Epoch {epoch + 1}/{epochs}",
            unit="batch",
        )

        for start in progress:
            batch = examples[start : start + batch_size]
            query_texts, item_texts = [], []
            group_size = 1 + len(batch[0][2])
            for query_text, positive_text, negative_texts in batch:
                query_texts.extend([query_text] * (1 + len(negative_texts)))
                item_texts.extend([positive_text] + negative_texts)

            # Explicitly re-enable autograd in case the caller notebook is inside
            # a no-grad context. Training forward/backward must build a graph.
            # enable_grad alone does not override inference_mode, which can disable
            # autograd graph construction even when parameters require gradients.
            with torch.inference_mode(False), torch.enable_grad():
                scores = model.score_pairs(query_texts, item_texts).view(len(batch), group_size)
                loss = _objective_loss(scores, objective)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            progress.set_postfix(loss=f"{loss.item():.4f}")

    return model, round(time.perf_counter() - started, 3)
