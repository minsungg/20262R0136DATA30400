"""Evaluation metrics for ranked catalog retrieval."""
import numpy as np
from tqdm.auto import tqdm


def recall_at_k_single(ranked_items, relevant_items, k=10):
    """Compute Recall@k for one query."""
    if k < 1:
        raise ValueError(f"k must be positive, got {k}.")

    relevant_items = set(relevant_items)
    if not relevant_items:
        return None

    retrieved = ranked_items[:k]
    return sum(item_id in relevant_items for item_id in retrieved) / len(
        relevant_items
    )


def evaluate_recall(predictions, qrels, k=10, show_progress=True):
    """Compute macro Recall@k over queries with at least one relevant item."""
    if k < 1:
        raise ValueError(f"k must be positive, got {k}.")

    query_results = predictions.items()
    if show_progress:
        query_results = tqdm(
            query_results,
            desc=f"Recall@{k}",
            leave=False,
        )

    recalls = []
    for query_id, ranked_items in query_results:
        recall = recall_at_k_single(
            ranked_items,
            qrels.get(query_id, []),
            k=k,
        )
        if recall is not None:
            recalls.append(recall)

    return {
        f"Recall@{k}": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        "n_queries": len(predictions),
    }
