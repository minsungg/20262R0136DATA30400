"""Write and validate the final ranked-item submission CSV."""
import csv
from pathlib import Path

from .config import SUBMISSION_PATH, TOP_K


def write_submission(
    test_queries,
    predictions,
    catalog_id_set,
    path=SUBMISSION_PATH,
    top_k=TOP_K,
):
    """Write exactly top_k unique catalog IDs for every test query."""
    if top_k < 1:
        raise ValueError(f"top_k must be positive, got {top_k}.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["query_id", *[f"item_id_{rank}" for rank in range(1, top_k + 1)]]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for query in test_queries:
            query_id = query["query_id"]
            if query_id not in predictions:
                raise KeyError(f"Missing predictions for test query {query_id}.")

            item_ids = list(predictions[query_id])[:top_k]
            if len(item_ids) != top_k:
                raise ValueError(
                    f"Query {query_id} has {len(item_ids)} predictions; "
                    f"expected exactly {top_k}."
                )
            if len(set(item_ids)) != top_k:
                raise ValueError(f"Query {query_id} has duplicate item predictions.")

            unknown_ids = [item_id for item_id in item_ids if item_id not in catalog_id_set]
            if unknown_ids:
                raise ValueError(
                    f"Query {query_id} contains item IDs outside the catalog: "
                    f"{unknown_ids[:5]}"
                )

            row = {"query_id": query_id}
            row.update({
                f"item_id_{rank}": item_id
                for rank, item_id in enumerate(item_ids, start=1)
            })
            writer.writerow(row)

    # Read the file back to catch malformed or incomplete output immediately.
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        if reader.fieldnames != fieldnames:
            raise ValueError("Submission columns do not match the required schema.")

    expected_query_ids = [query["query_id"] for query in test_queries]
    actual_query_ids = [row["query_id"] for row in rows]
    if actual_query_ids != expected_query_ids:
        raise ValueError("Submission query IDs or row order do not match the test set.")

    return path
