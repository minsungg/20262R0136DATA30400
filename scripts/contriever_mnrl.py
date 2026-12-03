"""Contriever fine-tuning with Multiple Negatives Ranking Loss."""
import math, random, time
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from tqdm.auto import tqdm
from .config import DEVICE
from .text_utils import get_item_text, get_query_reviews

DEFAULT_MODEL_NAME = "facebook/contriever-msmarco"

class ContrieverMNRL:
    def __init__(self, model_name=DEFAULT_MODEL_NAME, max_length=512):
        self.model_name = model_name
        self.max_length = int(max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name).to(DEVICE)
        self.encoder.gradient_checkpointing_enable()
        self.training_stats = {}

    def _encode(self, texts):
        tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        tokens = {key: value.to(DEVICE) for key, value in tokens.items()}
        output = self.encoder(**tokens)
        mask = tokens["attention_mask"].unsqueeze(-1).to(output.last_hidden_state.dtype)
        pooled = (output.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return nn.functional.normalize(pooled, p=2, dim=-1)

    @torch.no_grad()
    def score_candidate_groups(self, query_review_groups, candidate_texts, batch_size=128):
        self.encoder.eval()
        query_texts = [" [SEP] ".join(reviews) for reviews in query_review_groups]
        unique_queries = list(dict.fromkeys(query_texts))
        unique_items = list(dict.fromkeys(item for group in candidate_texts for item in group))
        def encode_chunks(texts, label):
            vectors = []
            for start in tqdm(range(0, len(texts), batch_size), desc=label):
                vectors.append(self._encode(texts[start:start + batch_size]).float())
            return torch.cat(vectors, dim=0) if vectors else torch.empty((0, self.encoder.config.hidden_size), device=DEVICE)
        qvec = encode_chunks(unique_queries, "MNRL query encoding")
        ivec = encode_chunks(unique_items, "MNRL item encoding")
        qmap = {text: i for i, text in enumerate(unique_queries)}
        imap = {text: i for i, text in enumerate(unique_items)}
        outputs = []
        for query_text, candidates in zip(query_texts, candidate_texts):
            if not candidates:
                outputs.append([])
                continue
            indices = torch.tensor([imap[text] for text in candidates], device=DEVICE)
            scores = ivec.index_select(0, indices) @ qvec[qmap[query_text]]
            outputs.append(scores.float().cpu().tolist())
        return outputs

def _mnrl_loss(logits, query_positive_ids, candidate_item_ids):
    positive_mask = torch.tensor(
        [[gold_id == candidate_id for candidate_id in candidate_item_ids]
         for gold_id in query_positive_ids],
        dtype=torch.bool,
        device=logits.device,
    )
    numerator = torch.logsumexp(
        logits.masked_fill(~positive_mask, float("-inf")), dim=1
    )
    denominator = torch.logsumexp(logits, dim=1)
    return (denominator - numerator).mean()

def train_contriever_mnrl(train_queries, catalog, epochs=3, batch_size=64, learning_rate=2e-5, max_length=512, warmup_ratio=0.06, use_amp=True, drop_last=True, seed=42, model_name=DEFAULT_MODEL_NAME):
    lookup = {item["item_id"]: get_item_text(item) for item in catalog}
    examples = [(get_query_reviews(q), q["item_id"], lookup[q["item_id"]]) for q in train_queries if q["item_id"] in lookup]
    if len(examples) < batch_size:
        raise ValueError(f"Need at least one full batch of {batch_size}; got {len(examples)} examples.")
    steps_per_epoch = len(examples) // batch_size if drop_last else math.ceil(len(examples) / batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = math.ceil(total_steps * warmup_ratio)
    model = ContrieverMNRL(model_name, max_length)
    optimizer = torch.optim.AdamW(model.encoder.parameters(), lr=learning_rate)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    amp_enabled = bool(use_amp and DEVICE.type == "cuda")
    amp_dtype = torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled and amp_dtype == torch.float16)
    stats = {"num_examples": len(examples), "steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "warmup_steps": warmup_steps, "learning_rate": learning_rate, "batch_size": batch_size, "epochs": epochs, "max_length": max_length, "warmup_ratio": warmup_ratio, "amp_enabled": amp_enabled, "amp_dtype": str(amp_dtype) if amp_enabled else None, "drop_last": drop_last, "model_name": model_name}
    started = time.perf_counter()
    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(examples)
        model.encoder.train()
        progress = tqdm(range(0, len(examples), batch_size), desc=f"MNRL epoch {epoch + 1}/{epochs}")
        for start in progress:
            batch = examples[start:start + batch_size]
            if drop_last and len(batch) < batch_size:
                continue
            query_texts = [" [SEP] ".join(row[0]) for row in batch]
            positive_ids = [row[1] for row in batch]
            item_text_by_id = {row[1]: row[2] for row in batch}
            unique_positive_ids = list(dict.fromkeys(positive_ids))
            item_texts = [item_text_by_id[item_id] for item_id in unique_positive_ids]
            with torch.autocast(device_type=DEVICE.type, dtype=amp_dtype, enabled=amp_enabled):
                query_vectors = model._encode(query_texts)
                item_vectors = model._encode(item_texts)
                logits = (query_vectors @ item_vectors.T) * 20.0
                loss = _mnrl_loss(logits, positive_ids, unique_positive_ids)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            progress.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
    stats["training_time_sec"] = round(time.perf_counter() - started, 3)
    model.encoder.gradient_checkpointing_disable()
    model.encoder.eval()
    model.training_stats = stats
    return model, stats["training_time_sec"]
