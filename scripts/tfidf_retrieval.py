"""TF-IDF lexical retrieval baseline and experiment tracking."""
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .text_utils import get_item_text, get_query_reviews
from .evaluation import evaluate_recall
from .experiment.runner import ExperimentRun


class TFIDFRetriever:
    def __init__(self, catalog, catalog_ids, max_features=None, ngram_range=(1, 2), aggregation_top_n=1):
        if not 1 <= aggregation_top_n <= 5:
            raise ValueError(f"aggregation_top_n must be between 1 and 5, got {aggregation_top_n}")
        self.aggregation_top_n = aggregation_top_n
        self.ids = list(catalog_ids)
        if len(catalog) != len(self.ids):
            raise ValueError("catalog and catalog_ids must have equal lengths")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("catalog_ids must be unique")
        texts = [get_item_text(item) for item in catalog]
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=ngram_range
        )
        self.catalog_vectors = self.vectorizer.fit_transform(texts)

    def retrieve_with_scores(self, queries, top_k=10, query_batch_size=64):
        """Retrieve in bounded query batches to avoid a full test-set similarity matrix."""
        if top_k < 1 or top_k > len(self.ids):
            raise ValueError(f"top_k must be between 1 and {len(self.ids)}, got {top_k}")
        if query_batch_size < 1:
            raise ValueError("query_batch_size must be positive")

        predictions, score_map = {}, {}
        for start in range(0, len(queries), query_batch_size):
            query_batch = queries[start:start + query_batch_size]
            review_texts = [
                review for query in query_batch for review in get_query_reviews(query)
            ]
            review_vectors = self.vectorizer.transform(review_texts)
            similarities = review_vectors @ self.catalog_vectors.T

            for i, query in enumerate(query_batch):
                review_scores = similarities[i * 5:(i + 1) * 5].toarray()
                top_review_scores = np.partition(
                    review_scores, kth=5 - self.aggregation_top_n, axis=0
                )[-self.aggregation_top_n:]
                averaged = top_review_scores.mean(axis=0)
                indices = np.argsort(averaged)[::-1][:top_k]
                qid = query["query_id"]
                predictions[qid] = [self.ids[j] for j in indices]
                score_map[qid] = [float(averaged[j]) for j in indices]

            del review_texts, review_vectors, similarities
        return predictions, score_map

    def retrieve(self, queries, top_k=10, query_batch_size=64):
        predictions, _ = self.retrieve_with_scores(
            queries, top_k=top_k, query_batch_size=query_batch_size
        )
        return predictions


def run_tfidf_experiment(
    catalog,
    catalog_ids,
    validation_queries,
    qrels,
    top_k=10,
    max_features=None,
    ngram_range=(1, 2),
    aggregation_top_n=1,
    experiment_root="experiments",
    experiment_id="TFIDF",
    name="TFIDF_baseline",
):
    """Fit TF-IDF on the catalog, retrieve validation queries, and track the run."""
    config = {
        "experiment_id": experiment_id,
        "name": name,
        "architecture": "sparse_retrieval",
        "training_method": "none",
        "retriever": "TF-IDF",
        "query_representation": "top_n_of_five_independent_review_scores",
        "aggregation_top_n": aggregation_top_n,
        "max_features": max_features,
        "ngram_range": list(ngram_range),
        "top_k": top_k,
        "evaluation_split": "validation",
        "num_catalog_items": len(catalog),
        "num_validation_queries": len(validation_queries),
    }

    with ExperimentRun(config, experiment_root=experiment_root) as run:
        run.logger.info("Building TF-IDF index")
        index_start = perf_counter()
        retriever = TFIDFRetriever(
            catalog, catalog_ids, max_features=max_features, ngram_range=ngram_range,
            aggregation_top_n=aggregation_top_n,
        )
        index_build_time = perf_counter() - index_start
        run.logger.info("TF-IDF index built in %.3f sec", index_build_time)

        run.logger.info("Retrieving validation candidates")
        retrieval_start = perf_counter()
        predictions, scores = retriever.retrieve_with_scores(
            validation_queries, top_k=top_k
        )
        inference_time = perf_counter() - retrieval_start

        metrics = evaluate_recall(predictions, qrels, k=top_k)
        metrics.update({
            "index_build_time_sec": round(index_build_time, 3),
            "inference_time_sec": round(inference_time, 3),
            "inference_time_per_query_sec": round(
                inference_time / max(len(validation_queries), 1), 6
            ),
        })
        run.log_metrics(metrics)
        run.save_predictions(predictions, scores)
        run.record["index_build_time_sec"] = round(index_build_time, 3)
        run.record["inference_time_sec"] = round(inference_time, 3)
        run.logger.info("TF-IDF experiment complete: %s", metrics)

    return predictions, metrics, retriever
