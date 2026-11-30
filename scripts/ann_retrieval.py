"""IVF-ANN candidate generation followed by BM25 candidate reranking.

Embeddings and FAISS indexes are built in memory for each run. Nothing is
persisted to disk. The dense encoder is supplied by DenseRetriever so its
catalog embeddings are computed only once per experiment.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import faiss
import numpy as np
import torch

from .text_utils import get_item_text, get_query_text


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


class IVFANNRetriever:
    """K-means/IVF-style ANN over normalized dense catalog embeddings."""

    def __init__(
        self,
        dense_retriever,
        nlist: int = 100,
        nprobe: int = 5,
    ):
        self.dense = dense_retriever
        self.ids = list(dense_retriever.ids)
        vectors = dense_retriever.emb.detach().float().cpu().numpy()
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        faiss.normalize_L2(vectors)

        if not len(vectors):
            raise ValueError("Cannot build an ANN index from an empty catalog.")

        self.dimension = vectors.shape[1]
        self.nlist = min(int(nlist), len(vectors))
        if self.nlist < 1:
            raise ValueError("nlist must be at least 1.")

        quantizer = faiss.IndexFlatIP(self.dimension)
        self.index = faiss.IndexIVFFlat(
            quantizer,
            self.dimension,
            self.nlist,
            faiss.METRIC_INNER_PRODUCT,
        )
        self.index.train(vectors)
        self.index.add(vectors)
        self.index.nprobe = min(max(1, int(nprobe)), self.nlist)

    @torch.no_grad()
    def retrieve_with_scores(self, queries, top_k: int = 1000):
        query_embeddings = self.dense.model.encode(
            [get_query_text(query) for query in queries],
            batch_size=self.dense.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        query_embeddings = np.ascontiguousarray(
            query_embeddings, dtype=np.float32
        )
        k = min(int(top_k), len(self.ids))
        scores, indices = self.index.search(query_embeddings, k)
        predictions, score_map = {}, {}
        for row, query in enumerate(queries):
            valid = indices[row] >= 0
            predictions[query["query_id"]] = [
                self.ids[index] for index in indices[row][valid]
            ]
            score_map[query["query_id"]] = [
                float(score) for score in scores[row][valid]
            ]
        return predictions, score_map

    def retrieve(self, queries, top_k: int = 1000):
        predictions, _ = self.retrieve_with_scores(queries, top_k)
        return predictions


class BM25CandidateReranker:
    """Score only supplied ANN candidates with corpus-level BM25 statistics.

    This is a candidate-restricted BM25 stage: document frequency and average
    document length are computed once over the full catalog, while per-query
    scoring is limited to the ANN candidate IDs.
    """

    def __init__(self, catalog, catalog_ids, k1: float = 1.5, b: float = 0.75):
        self.ids = list(catalog_ids)
        self.k1 = float(k1)
        self.b = float(b)
        self.documents = {
            item["item_id"]: _tokenize(get_item_text(item))
            for item in catalog
        }
        self.doc_lengths = {
            item_id: len(tokens) for item_id, tokens in self.documents.items()
        }
        self.avgdl = (
            sum(self.doc_lengths.values()) / max(len(self.doc_lengths), 1)
        )
        self.doc_freq = Counter()
        for tokens in self.documents.values():
            self.doc_freq.update(set(tokens))
        self.num_docs = len(self.documents)
        self.idf = {
            term: math.log(
                1.0 + (self.num_docs - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in self.doc_freq.items()
        }
        self.term_freq = {
            item_id: Counter(tokens) for item_id, tokens in self.documents.items()
        }

    def score_candidates(self, query_text: str, candidate_ids):
        query_terms = _tokenize(query_text)
        scores = []
        for item_id in candidate_ids:
            frequencies = self.term_freq.get(item_id)
            if not frequencies:
                scores.append(0.0)
                continue
            doc_len = self.doc_lengths[item_id]
            norm = self.k1 * (
                1.0 - self.b + self.b * doc_len / max(self.avgdl, 1e-12)
            )
            score = 0.0
            for term in query_terms:
                tf = frequencies.get(term, 0)
                if tf:
                    score += self.idf.get(term, 0.0) * (
                        tf * (self.k1 + 1.0) / (tf + norm)
                    )
            scores.append(float(score))
        return scores

    def rerank(self, queries, candidates, top_k: int = 200):
        predictions, score_map = {}, {}
        for query in queries:
            qid = query["query_id"]
            candidate_ids = candidates.get(qid, [])
            scores = self.score_candidates(get_query_text(query), candidate_ids)
            order = sorted(
                range(len(candidate_ids)),
                key=lambda index: scores[index],
                reverse=True,
            )[:top_k]
            predictions[qid] = [candidate_ids[index] for index in order]
            score_map[qid] = [scores[index] for index in order]
        return predictions, score_map


class ANNThenBM25Retriever:
    """ANN candidate generation -> BM25 scoring within the ANN shortlist."""

    def __init__(self, ann, bm25_reranker, ann_k: int = 1000, bm25_k: int = 200):
        self.ann = ann
        self.bm25 = bm25_reranker
        self.ann_k = int(ann_k)
        self.bm25_k = int(bm25_k)

    def generate_ann_candidates(self, queries):
        return self.ann.retrieve(queries, top_k=self.ann_k)

    def retrieve_with_scores(self, queries):
        candidates = self.generate_ann_candidates(queries)
        return self.bm25.rerank(queries, candidates, top_k=self.bm25_k)

    def retrieve(self, queries, top_k: int | None = None):
        predictions, _ = self.retrieve_with_scores(queries)
        if top_k is None:
            return predictions
        return {qid: ids[:top_k] for qid, ids in predictions.items()}
