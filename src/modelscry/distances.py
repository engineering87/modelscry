"""Per-probe distance functions, spec section 7.1.

All functions are pure and operate on plain data so that the matching layer
is testable offline against saved artifacts, without live endpoints.
"""

from __future__ import annotations

import math

from .models import EvidenceRecord, TokenLogprob

MIN_INTERSECTION = 3


def _renormalized_probs(
    candidates: list[TokenLogprob], keep: set[str]
) -> dict[str, float]:
    probs = {c.token: math.exp(c.logprob) for c in candidates if c.token in keep}
    total = sum(probs.values())
    if total <= 0.0:
        return {}
    return {t: p / total for t, p in probs.items()}


def kl_symmetric(
    a: list[TokenLogprob], b: list[TokenLogprob]
) -> float | None:
    """Symmetrized KL divergence over the intersection of candidate token
    strings, with probability mass renormalized over the intersection.

    Returns None when the intersection has fewer than MIN_INTERSECTION
    candidates, in which case the probe contributes rank distance only.
    """
    inter = {x.token for x in a} & {x.token for x in b}
    if len(inter) < MIN_INTERSECTION:
        return None
    pa = _renormalized_probs(a, inter)
    pb = _renormalized_probs(b, inter)
    if not pa or not pb:
        return None
    eps = 1e-12
    kl_ab = sum(pa[t] * math.log((pa[t] + eps) / (pb[t] + eps)) for t in inter)
    kl_ba = sum(pb[t] * math.log((pb[t] + eps) / (pa[t] + eps)) for t in inter)
    return 0.5 * (kl_ab + kl_ba)


def rank_biased_overlap(
    a: list[TokenLogprob], b: list[TokenLogprob], p: float = 0.9
) -> float:
    """Rank-biased overlap (Webber et al., 2010) on the two candidate
    rankings, truncated at the shorter list. Returns a similarity in [0, 1]."""
    ra = [x.token for x in a]
    rb = [x.token for x in b]
    depth = min(len(ra), len(rb))
    if depth == 0:
        return 0.0
    seen_a: set[str] = set()
    seen_b: set[str] = set()
    weighted_sum = 0.0
    for d in range(1, depth + 1):
        seen_a.add(ra[d - 1])
        seen_b.add(rb[d - 1])
        agreement = len(seen_a & seen_b) / d
        weighted_sum += (p ** (d - 1)) * agreement
    return (1 - p) * weighted_sum / (1 - p ** depth)


def rank_distance(a: list[TokenLogprob], b: list[TokenLogprob]) -> float:
    """D_rank, spec 7.1: one minus rank-biased overlap, clamped to [0, 1]."""
    return min(1.0, max(0.0, 1.0 - rank_biased_overlap(a, b)))


def divergence_index_distance(a: str, b: str, tokens_hint: int = 0) -> float:
    """D_div, spec 7.1, computed on whitespace-agnostic character alignment
    when token sequences are unavailable, or on token sequences when the
    caller provides them through greedy_token_logprobs upstream.

    Character-level fallback: 1 - (i / N) where i is the index of the first
    divergent character and N is the compared length."""
    n = max(len(a), len(b))
    if n == 0:
        return 0.0
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    if i == limit and len(a) == len(b):
        return 0.0
    return 1.0 - (i / n)


def divergence_index_tokens(
    a: list[list[TokenLogprob]], b: list[list[TokenLogprob]]
) -> float:
    """D_div on greedy token sequences: compares the argmax token at each
    position; distance is 1 - (first divergent index / compared length)."""
    n = max(len(a), len(b))
    if n == 0:
        return 0.0
    limit = min(len(a), len(b))
    i = 0
    while i < limit:
        ta = a[i][0].token if a[i] else None
        tb = b[i][0].token if b[i] else None
        if ta != tb:
            break
        i += 1
    if i == limit and len(a) == len(b):
        return 0.0
    return 1.0 - (i / n)


def probe_distance(
    ra: EvidenceRecord, rb: EvidenceRecord
) -> float | None:
    """Composite per-probe distance. Uses the strongest evidence available
    on both sides; returns None when the probe is not comparable."""
    if ra.error or rb.error:
        return None
    if ra.top_logprobs and rb.top_logprobs:
        kl = kl_symmetric(ra.top_logprobs, rb.top_logprobs)
        dr = rank_distance(ra.top_logprobs, rb.top_logprobs)
        parts = [d for d in (kl, dr) if d is not None]
        base = sum(parts) / len(parts)
    elif ra.greedy_text is not None and rb.greedy_text is not None:
        base = divergence_index_distance(ra.greedy_text, rb.greedy_text)
    else:
        return None
    if ra.greedy_token_logprobs and rb.greedy_token_logprobs:
        base = 0.5 * base + 0.5 * divergence_index_tokens(
            ra.greedy_token_logprobs, rb.greedy_token_logprobs
        )
    return base
