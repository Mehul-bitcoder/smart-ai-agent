from __future__ import annotations

from typing import Dict, Iterable, List, Tuple


def reciprocal_rank_fusion(
    ranked_lists: Iterable[List[Tuple[str, float]]],
    k: int = 60,
    constant: float = 60.0,
) -> List[Tuple[str, float]]:
    """
    Reciprocal Rank Fusion (RRF).

    Args:
        ranked_lists: Iterable of ranked lists where each element is a list of
            (doc_id, score) sorted in descending order by score.
        k: Number of top items to return.
        constant: RRF constant to smooth ranks (typical: 60).

    Returns:
        A fused ranked list of (doc_id, fused_score) sorted by fused_score desc.
    """
    fused_scores: Dict[str, float] = {}

    for ranked in ranked_lists:
        for rank, (doc_id, _score) in enumerate(ranked, start=1):
            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (
                constant + rank
            )

    fused = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    return fused[: max(0, k)]
