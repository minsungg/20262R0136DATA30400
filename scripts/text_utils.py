def get_item_text(item):
    return " ".join(
        str(item[k]) for k in ("title", "name", "description", "text")
        if item.get(k)
    )


def get_query_reviews(instance):
    """Return the five review texts separately, preserving review order."""
    reviews = [str(r.get("text", "")).strip() for r in instance["reviews"]]
    if len(reviews) != 5:
        raise ValueError(
            f"Expected exactly five reviews for query {instance.get('query_id')}, "
            f"got {len(reviews)}"
        )
    empty_indices = [i for i, review in enumerate(reviews) if not review]
    if empty_indices:
        raise ValueError(
            f"Query {instance.get('query_id')} contains empty review text "
            f"at zero-based positions {empty_indices}"
        )
    return reviews


def get_query_text(instance):
    """Legacy helper; new retrieval paths should use get_query_reviews."""
    return " ".join(text for text in get_query_reviews(instance) if text)
