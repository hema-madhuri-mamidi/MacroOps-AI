
import re
import pandas as pd


STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were",
    "what", "how", "when", "where", "why", "should",
    "would", "could", "can", "do", "does", "i", "we",
    "you", "to", "for", "of", "in", "on", "and", "or",
    "with", "my", "me", "it", "this", "that"
}


def tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9]+", str(text).lower())
    return {word for word in words if word not in STOP_WORDS}


def search_sop(
    datasets: dict[str, pd.DataFrame],
    query: str,
    top_k: int = 5,
    exception_category: str | None = None,
) -> list[dict]:

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty")

    if top_k < 1 or top_k > 20:
        raise ValueError("top_k must be between 1 and 20")

    sop_data = datasets["sop_knowledge"].copy()

    # Only approved SOP content is used for operational guidance.
    sop_data = sop_data[
        sop_data["approval_status"].astype(str).str.casefold()
        == "approved"
    ]

    if exception_category:
        matching = sop_data[
            sop_data["exception_category"].astype(str).str.casefold()
            == exception_category.casefold()
        ]

        # If no exact category exists, retain all approved SOPs
        # and use relevance scoring instead.
        if not matching.empty:
            sop_data = matching

    query_words = tokenize(query)

    if not query_words:
        raise ValueError("Search query must contain meaningful words")

    results = []

    for _, row in sop_data.iterrows():
        title = str(row["title"])
        section = str(row["section"])
        content = str(row["text"])
        category = str(row["exception_category"])

        title_words = tokenize(title)
        section_words = tokenize(section)
        content_words = tokenize(content)
        category_words = tokenize(category)

        score = (
            len(query_words & title_words) * 4
            + len(query_words & section_words) * 3
            + len(query_words & category_words) * 3
            + len(query_words & content_words)
        )

        if score > 0:
            results.append({
                "document_id": row["document_id"],
                "title": title,
                "section": section,
                "content": content,
                "exception_category": category,
                "version": row["version"],
                "owner": row["owner"],
                "relevance_score": score,
            })

    results.sort(
        key=lambda item: item["relevance_score"],
        reverse=True,
    )

    return results[:top_k]
