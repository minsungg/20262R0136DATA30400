"""Dataset loading, schema validation, and deterministic train/validation split."""
import json
import random
from pathlib import Path

from .config import DATA_DIR, SEED, VAL_SIZE


def load_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def load_data(data_dir=DATA_DIR):
    """Load catalog, labeled training queries, and unlabeled test queries."""
    data_dir = Path(data_dir)
    return (
        load_json(data_dir / "catalog.json"),
        load_json(data_dir / "train_gold.json"),
        load_json(data_dir / "test_queries.json"),
    )


def validate_data(catalog, train_gold, test_queries):
    """Validate the fixed project dataset schema and return ID collections."""
    catalog_ids = [item["item_id"] for item in catalog]
    train_query_ids = [query["query_id"] for query in train_gold]
    test_query_ids = [query["query_id"] for query in test_queries]

    expected_sizes = (
        ("catalog", catalog_ids, 50_000),
        ("training queries", train_query_ids, 20_000),
        ("test queries", test_query_ids, 19_858),
    )
    for label, values, expected_size in expected_sizes:
        if len(values) != expected_size:
            raise ValueError(
                f"Expected {expected_size:,} {label}, received {len(values):,}."
            )
        if len(set(values)) != len(values):
            raise ValueError(f"{label.capitalize()} contain duplicate IDs.")

    catalog_id_set = set(catalog_ids)
    unknown_positive_ids = {
        query["item_id"] for query in train_gold
        if query["item_id"] not in catalog_id_set
    }
    if unknown_positive_ids:
        raise ValueError(
            f"Training labels contain item IDs outside the catalog: "
            f"{list(unknown_positive_ids)[:5]}"
        )

    all_queries = [*train_gold, *test_queries]
    for query in all_queries:
        reviews = query.get("reviews", [])
        if len(reviews) != 5:
            raise ValueError(
                f"Query {query.get('query_id')} must contain exactly five reviews."
            )

    return catalog_ids, catalog_id_set, test_query_ids


def split_train_validation(data, val_size=VAL_SIZE, seed=SEED):
    """Create a deterministic holdout split without modifying the input list."""
    if not 0 < val_size < len(data):
        raise ValueError(
            f"val_size must be between 1 and {len(data) - 1}, got {val_size}."
        )

    indices = list(range(len(data)))
    random.Random(seed).shuffle(indices)
    validation_indices = indices[:val_size]
    training_indices = indices[val_size:]

    train_split = [data[index] for index in training_indices]
    validation_split = [data[index] for index in validation_indices]
    return train_split, validation_split
