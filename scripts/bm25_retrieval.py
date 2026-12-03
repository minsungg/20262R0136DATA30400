"""BM25 lexical retrieval baselines and variant experiments."""

from time import perf_counter

import bm25s

from .text_utils import get_item_text, get_query_reviews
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
        aggregation_mode="candidate",
        candidate_multiplier=5,
        review_batch_size=32,
        aggregation_top_n=1,
    ):
        if method not in BM25_METHODS:
            raise ValueError(
                f"Unsupported BM25 method: {method!r}. "
                f"Choose from: {', '.join(BM25_METHODS)}"
            )

        if not 1 <= aggregation_top_n <= 5:
            raise ValueError(f"aggregation_top_n must be between 1 and 5, got {aggregation_top_n}")
        self.aggregation_top_n = aggregation_top_n
        self.ids = list(catalog_ids)
        if len(catalog) != len(self.ids):
            raise ValueError("catalog and catalog_ids must have equal lengths")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("catalog_ids must be unique")
        tokens = bm25s.tokenize(
            [get_item_text(item) for item in catalog],
            stopwords="en",
            show_progress=False,
        )
        self.method = method
        self.k1 = k1
        self.b = b
        if aggregation_mode not in ("exact", "candidate"):
            raise ValueError("aggregation_mode must be 'exact' or 'candidate'")
        if candidate_multiplier < 1 or review_batch_size < 1:
            raise ValueError("candidate_multiplier and review_batch_size must be positive")
        self.aggregation_mode = aggregation_mode
        self.candidate_multiplier = candidate_multiplier
        self.review_batch_size = review_batch_size
        self.index = bm25s.BM25(method=method, k1=k1, b=b)
        self.index.index(tokens, show_progress=False)

    def retrieve_with_scores(self, queries, top_k=10, aggregation_mode=None):
        """Rank by each item's mean of its top-N per-review BM25 scores.

        Exact mode scores every catalog item per review. Candidate mode uses a
        Top-C union and treats omitted review-item scores as zero.
        """
        mode = aggregation_mode or self.aggregation_mode
        if mode not in ("exact", "candidate"):
            raise ValueError("aggregation_mode must be 'exact' or 'candidate'")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if top_k > len(self.ids):
            raise ValueError(f"top_k={top_k} exceeds catalog size={len(self.ids)}")

        predictions, score_map = {}, {}
        candidate_k = len(self.ids) if mode == "exact" else min(
            len(self.ids), max(top_k * self.candidate_multiplier, top_k)
        )

        if mode == "exact":
            for query in queries:
                item_review_scores = {}
                reviews = get_query_reviews(query)
                for start in range(0, len(reviews), self.review_batch_size):
                    batch_reviews = reviews[start:start + self.review_batch_size]
                    tokens = bm25s.tokenize(batch_reviews, stopwords="en", show_progress=False)
                    results, scores = self.index.retrieve(
                        tokens, corpus=self.ids, k=candidate_k,
                        show_progress=False, leave_progress=False,
                    )
                    for item_ids, item_scores in zip(results, scores):
                        for item_id, score in zip(item_ids, item_scores):
                            item_review_scores.setdefault(item_id, []).append(float(score))
                ranked = sorted(
                    ((item_id, sum(sorted(scores, reverse=True)[:self.aggregation_top_n]) / self.aggregation_top_n)
                     for item_id, scores in item_review_scores.items()),
                    key=lambda pair: pair[1], reverse=True
                )[:top_k]
                qid = query["query_id"]
                predictions[qid] = [item_id for item_id, _ in ranked]
                score_map[qid] = [float(score) for _, score in ranked]
            return predictions, score_map

        accumulated = [dict() for _ in queries]
        review_texts = [review for query in queries for review in get_query_reviews(query)]
        for start in range(0, len(review_texts), self.review_batch_size):
            batch_reviews = review_texts[start:start + self.review_batch_size]
            tokens = bm25s.tokenize(batch_reviews, stopwords="en", show_progress=False)
            results, scores = self.index.retrieve(
                tokens, corpus=self.ids, k=candidate_k,
                show_progress=False, leave_progress=False,
            )
            for offset, (item_ids, item_scores) in enumerate(zip(results, scores)):
                bucket = accumulated[(start + offset) // 5]
                for item_id, score in zip(item_ids, item_scores):
                    bucket.setdefault(item_id, []).append(float(score))
        for query, totals in zip(queries, accumulated):
            ranked = sorted(
                ((item_id, sum(sorted(scores, reverse=True)[:self.aggregation_top_n]) / self.aggregation_top_n)
                 for item_id, scores in totals.items()),
                key=lambda pair: pair[1], reverse=True
            )[:top_k]
            qid = query["query_id"]
            predictions[qid] = [item_id for item_id, _ in ranked]
            score_map[qid] = [float(score) for _, score in ranked]
        return predictions, score_map

    def retrieve(self, queries, top_k=10, aggregation_mode=None):
        predictions, _ = self.retrieve_with_scores(queries, top_k=top_k, aggregation_mode=aggregation_mode)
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
    aggregation_mode="candidate",
    candidate_multiplier=5,
    aggregation_top_n=1,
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
        "aggregation_mode": aggregation_mode,
        "candidate_multiplier": candidate_multiplier,
        "query_representation": "top_n_of_five_independent_review_scores",
        "aggregation_top_n": aggregation_top_n,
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
            catalog, catalog_ids, k1=k1, b=b, method=method,
            aggregation_mode=aggregation_mode,
            candidate_multiplier=candidate_multiplier,
            aggregation_top_n=aggregation_top_n,
        )
        index_build_time = perf_counter() - index_start
        run.logger.info("BM25 index built in %.3f sec", index_build_time)

        run.logger.info("Retrieving validation candidates")
        retrieval_start = perf_counter()
        predictions, scores = retriever.retrieve_with_scores(
            validation_queries, top_k=top_k, aggregation_mode=aggregation_mode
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
    aggregation_modes=("candidate", "exact"),
    aggregation_top_n=1,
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
            for aggregation_mode in aggregation_modes:
                run_name = f"BM25_{method}_{aggregation_mode}_k1-{k1}_b-{b}"
                key = (method, aggregation_mode, k1, b)
                _, metrics, _ = run_bm25_experiment(
                    catalog=catalog,
                    catalog_ids=catalog_ids,
                    validation_queries=validation_queries,
                    qrels=qrels,
                    top_k=top_k,
                    k1=k1,
                    b=b,
                    method=method,
                    aggregation_mode=aggregation_mode,
                    experiment_root=experiment_root,
                    experiment_id=experiment_id,
                    name=run_name,
                    aggregation_top_n=aggregation_top_n,
                )
                results[key] = metrics

    return results
