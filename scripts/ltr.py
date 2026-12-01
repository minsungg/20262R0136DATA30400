"""Learning-to-rank models for candidate reranking.

Token-level representations are computed on demand. No token embeddings are
precomputed or persisted.
"""
import random
import time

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


class LTRModel(nn.Module):
    def __init__(self, architecture, model_name=BASE_MODEL_NAME, max_length=256):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unsupported architecture: {architecture}")
        self.architecture = architecture
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden = self.encoder.config.hidden_size
        self.head = nn.Linear(self.hidden, 1) if architecture == "crossencoder" else None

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
            cls = self.encoder(**tokens).last_hidden_state[:, 0, :]
            return self.head(cls).squeeze(-1)

        qcls, qtokens, qmask = self._encode(query_texts)
        icls, itokens, imask = self._encode(item_texts)

        if self.architecture == "biencoder":
            return (
                nn.functional.normalize(qcls, dim=-1)
                * nn.functional.normalize(icls, dim=-1)
            ).sum(-1)

        # ColBERT-style MaxSim. Special tokens and padding are excluded.
        qvectors = nn.functional.normalize(qtokens, dim=-1)
        ivectors = nn.functional.normalize(itokens, dim=-1)
        similarity = torch.einsum("bqh,bth->bqt", qvectors, ivectors)
        similarity = similarity.masked_fill(~imask.unsqueeze(1), -1e4)
        max_similarity = similarity.max(dim=-1).values
        max_similarity = max_similarity.masked_fill(~qmask, 0.0)
        return max_similarity.sum(dim=-1) / qmask.sum(dim=-1).clamp(min=1)

    @torch.no_grad()
    def score_candidate_groups(self, query_texts, candidate_texts, batch_size=64, desc=None):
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
        hard_pool = [item_id for item_id in (hard_negative_candidates or {}).get(query["query_id"], []) if item_id != positive_id and item_id in lookup]
        if hard_pool:
            negative_ids = rng.sample(hard_pool, min(negatives, len(hard_pool)))
        else:
            negative_ids = []
            seen = {positive_id}
            while len(negative_ids) < min(negatives, len(item_ids) - 1):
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
):
    if objective not in OBJECTIVES:
        raise ValueError(f"Unsupported objective: {objective}")
    examples = _sample_examples(train_queries, catalog, negatives, seed, hard_negative_candidates)
    if not examples:
        raise ValueError("No valid training examples were created")

    model = LTRModel(architecture, model_name, max_length).to(DEVICE)
    # Explicitly enable gradients for all model parameters, even if a prior context
    # or loading configuration left some parameters frozen.
    model.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    started = time.perf_counter()

    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(examples)
        model.train()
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
