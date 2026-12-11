from collections import Counter

from .schemas import Assessment, Vote


def aggregate(candidates: list[Assessment], requested: int, threshold: float):
    counts = Counter(c.decision for c in candidates)
    ranking = counts.most_common()
    winner, votes = ranking[0] if ranking else (None, 0)
    agreement = votes / requested
    resolved = bool(
        winner and agreement >= threshold and (len(ranking) == 1 or votes > ranking[1][1])
    )
    vote = Vote(
        counts=counts,
        requested=requested,
        failed=requested - len(candidates),
        agreement=agreement,
        resolved=resolved,
    )
    return next((c for c in candidates if resolved and c.decision == winner), None), vote
