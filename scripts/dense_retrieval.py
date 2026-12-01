"""Dense retrieval using CLS-token embeddings from a Transformer encoder.

The pretrained model's CLS token is used directly instead of SentenceTransformers'
default pooling module (typically mean pooling for this checkpoint).
"""
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

from .config import DEVICE, BASE_MODEL_NAME, EMBEDDING_BATCH_SIZE, RETRIEVAL_CHUNK_SIZE
from .text_utils import get_item_text, get_query_text


class CLSEmbeddingModel:
    def __init__(self, model_name, device=DEVICE, max_seq_length=512):
        self.device = device
        self.max_seq_length = max_seq_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name).to(device)
        self.encoder.eval()

    @torch.no_grad()
    def encode(
        self,
        texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_tensor=False,
        convert_to_numpy=False,
        normalize_embeddings=False,
        **kwargs,
    ):
        vectors = []
        iterator = range(0, len(texts), batch_size)
        if show_progress_bar:
            from tqdm.auto import tqdm
            iterator = tqdm(iterator, desc="Encoding", unit="batch")
        for start in iterator:
            batch = texts[start:start + batch_size]
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            ).to(self.device)
            cls_vectors = self.encoder(**tokens).last_hidden_state[:, 0, :]
            if normalize_embeddings:
                cls_vectors = torch.nn.functional.normalize(cls_vectors, p=2, dim=-1)
            vectors.append(cls_vectors)
        if vectors:
            result = torch.cat(vectors, dim=0)
        else:
            result = torch.empty((0, self.encoder.config.hidden_size), device=self.device)
        if convert_to_numpy:
            return result.cpu().numpy()
        if convert_to_tensor:
            return result
        return result.cpu().numpy()


class DenseRetriever:
    def __init__(
        self,
        model,
        catalog,
        catalog_ids,
        batch_size=EMBEDDING_BATCH_SIZE,
        chunk_size=RETRIEVAL_CHUNK_SIZE,
    ):
        self.model = model
        self.ids = list(catalog_ids)
        self.batch_size = batch_size
        self.chunk_size = chunk_size
        self.emb = model.encode(
            [get_item_text(x) for x in catalog],
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

    @classmethod
    def from_pretrained(
        cls,
        catalog,
        catalog_ids,
        model_name=BASE_MODEL_NAME,
        max_seq_length=512,
        **kw,
    ):
        model = CLSEmbeddingModel(model_name, device=DEVICE, max_seq_length=max_seq_length)
        return cls(model, catalog, catalog_ids, **kw)

    def retrieve(self, queries, top_k=10):
        query_embeddings = self.model.encode(
            [get_query_text(q) for q in queries],
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        out = {}
        for start in range(0, len(queries), self.chunk_size):
            end = min(start + self.chunk_size, len(queries))
            indices = torch.topk(
                torch.matmul(query_embeddings[start:end], self.emb.T),
                k=top_k,
                dim=1,
            ).indices.cpu().numpy()
            for offset, row in enumerate(indices):
                out[queries[start + offset]["query_id"]] = [self.ids[i] for i in row]
        return out
