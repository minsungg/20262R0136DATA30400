"""TF-IDF lexical retrieval baseline and experiment tracking."""
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .text_utils import get_item_text, get_query_text
from .evaluation import evaluate_recall
from .experiment.runner import ExperimentRun


class TFIDFRetriever:
    def __init__(self, catalog, catalog_ids, max_features=None, ngram_range=(1, 2)):
        self.ids = list(catalog_ids)
        texts = [get_item_text(item) for item in catalog]
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=ngram_range
        )
        self.catalog_vectors = self.vectorizer.fit_transform(texts)

    def retrieve_with_scores(self, queries, top_k=10):
        query_texts = [get_query_text(query) for query in queries]
        query_vectors = self.vectorizer.transform(query_texts)
        similarities = query_vectors @ self.catalog_vectors.T

        predictions, score_map = {}, {}
        for i, query in enumerate(queries):
            row = similarities.getrow(i).toarray().ravel()
            top_indices = np.argsort(row)[::-1][:top_k]
            predictions[query["query_id"]] = [self.ids[j] for j in top_indices]
            score_map[query["query_id"]] = [float(row[j]) for j in top_indices]
        return predictions, score_map

    def retrieve(self, queries, top_k=10):
        predictions, _ = self.retrieve_with_scores(queries, top_k=top_k)
        return predictions


def run_tfidf_experiment(
    catalog,
    catalog_ids,
    validation_queries,
    qrels,
    top_k=10,
    max_features=None,
    ngram_range=(1, 2),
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
            catalog, catalog_ids, max_features=max_features, ngram_range=ngram_range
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
