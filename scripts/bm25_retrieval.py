"""BM25 lexical retrieval baselines and variant experiments."""

from time import perf_counter

import bm25s

from .text_utils import get_item_text, get_query_text
from .evaluation import evaluate_recall
from .experiment.runner import ExperimentRun


# Supported BM25 scoring variants in bm25s.
BM25_METHODS = ("lucene", "robertson", "atire", "bm25l", "bm25+")


class BM25Retriever:
    def __init__(
        self,
        catalog,
        catalog_ids,
        k1=1.5,
        b=0.75,
        method="lucene",
    ):
        if method not in BM25_METHODS:
            raise ValueError(
                f"Unsupported BM25 method: {method!r}. "
                f"Choose from: {', '.join(BM25_METHODS)}"
            )

        self.ids = list(catalog_ids)
        tokens = bm25s.tokenize(
            [get_item_text(item) for item in catalog],
            stopwords="en",
            show_progress=False,
        )
        self.method = method
        self.k1 = k1
        self.b = b
        self.index = bm25s.BM25(method=method, k1=k1, b=b)
        self.index.index(tokens, show_progress=False)

    def retrieve_with_scores(self, queries, top_k=10):
        """Return ranked item IDs and corresponding BM25 scores per query."""
        tokens = bm25s.tokenize(
            [get_query_text(query) for query in queries],
            stopwords="en",
            show_progress=False,
        )
        results, scores = self.index.retrieve(
            tokens,
            corpus=self.ids,
            k=top_k,
            show_progress=False,
            leave_progress=False,
        )
        predictions = {
            query["query_id"]: list(results[i])
            for i, query in enumerate(queries)
        }
        score_map = {
            query["query_id"]: [float(score) for score in scores[i]]
            for i, query in enumerate(queries)
        }
        return predictions, score_map

    def retrieve(self, queries, top_k=10):
        predictions, _ = self.retrieve_with_scores(queries, top_k=top_k)
        return predictions


def run_bm25_experiment(
    catalog,
    catalog_ids,
    validation_queries,
    qrels,
    top_k=10,
    k1=1.5,
    b=0.75,
    method="lucene",
    experiment_root="experiments",
    experiment_id="BM25",
    name="BM25_baseline",
):
    """Build one BM25 variant, evaluate validation queries, and track the run.

    Predictions and metrics are validation-only. Test queries should be reserved
    for the final submission workflow, not used for experiment selection.
    """
    config = {
        "experiment_id": experiment_id,
        "name": name,
        "architecture": "sparse_retrieval",
        "training_method": "none",
        "retriever": "BM25",
        "method": method,
        "k1": k1,
        "b": b,
        "top_k": top_k,
        "evaluation_split": "validation",
        "num_catalog_items": len(catalog),
        "num_validation_queries": len(validation_queries),
    }

    with ExperimentRun(config, experiment_root=experiment_root) as run:
        run.logger.info(
            "Building BM25 index (method=%s, k1=%s, b=%s)", method, k1, b
        )
        index_start = perf_counter()
        retriever = BM25Retriever(
            catalog, catalog_ids, k1=k1, b=b, method=method
        )
        index_build_time = perf_counter() - index_start
        run.logger.info("BM25 index built in %.3f sec", index_build_time)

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
        run.logger.info("BM25 experiment complete: %s", metrics)

    return predictions, metrics, retriever


def run_bm25_grid_experiment(
    catalog,
    catalog_ids,
    validation_queries,
    qrels,
    top_k=50,
    methods=BM25_METHODS,
    parameter_settings=None,
    experiment_root="experiments",
    experiment_id="BM25_VARIANTS",
):
    """Run comparable validation experiments across BM25 variants/settings.

    By default, all supported methods are compared with k1=1.5 and b=0.75.
    To additionally tune k1/b, pass a list such as:
        parameter_settings=[
            {"k1": 1.2, "b": 0.5},
            {"k1": 1.5, "b": 0.75},
            {"k1": 2.0, "b": 0.9},
        ]

    Each method/setting combination gets its own ExperimentRun directory.
    """
    if parameter_settings is None:
        parameter_settings = [{"k1": 1.5, "b": 0.75}]

    results = {}
    for method in methods:
        if method not in BM25_METHODS:
            raise ValueError(
                f"Unsupported BM25 method: {method!r}. "
                f"Choose from: {', '.join(BM25_METHODS)}"
            )

        for settings in parameter_settings:
            k1 = settings.get("k1", 1.5)
            b = settings.get("b", 0.75)
            run_name = f"BM25_{method}_k1-{k1}_b-{b}"
            key = (method, k1, b)

            _, metrics, _ = run_bm25_experiment(
                catalog=catalog,
                catalog_ids=catalog_ids,
                validation_queries=validation_queries,
                qrels=qrels,
                top_k=top_k,
                k1=k1,
                b=b,
                method=method,
                experiment_root=experiment_root,
                experiment_id=experiment_id,
                name=run_name,
            )
            # Predictions are already persisted by ExperimentRun. Keep only
            # compact metrics here so multiple full-catalog indexes/results
            # are not retained in memory across grid runs.
            results[key] = metrics

    return results
