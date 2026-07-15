"""Aggregation and verdicts, spec sections 7.2, 7.3, and 8."""

from __future__ import annotations

import datetime
import hashlib

from .distances import probe_distance
from .models import (
    EvidenceLevel,
    ModelReference,
    Outcome,
    ProbeSet,
    Signature,
    Thresholds,
    Verdict,
)


def signature_ref(sig: Signature) -> str:
    """Stable hash of a signature for verdict traceability."""
    payload = sig.model_dump_json(exclude_none=True)
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def aggregate_distance(
    bundle: Signature, reference: Signature, probe_set: ProbeSet
) -> tuple[float | None, int]:
    """Weighted mean of per-probe distances over shared, comparable probes.

    Returns (distance, probes_used); distance is None when no probe is
    comparable."""
    if bundle.probe_set_version != reference.probe_set_version:
        raise ValueError(
            "probe_set_version mismatch: artifacts are not comparable (spec 4.1)"
        )
    weights = {p.id: p.weight for p in probe_set.probes}
    ra = bundle.records_by_probe()
    rb = reference.records_by_probe()
    num = 0.0
    den = 0.0
    used = 0
    for pid in ra.keys() & rb.keys():
        d = probe_distance(ra[pid], rb[pid])
        if d is None:
            continue
        w = weights.get(pid, 1.0)
        num += w * d
        den += w
        used += 1
    if den == 0.0:
        return None, 0
    return num / den, used


def effective_level(bundle: Signature, reference: Signature) -> EvidenceLevel:
    if (
        bundle.evidence_level == EvidenceLevel.L1
        and reference.evidence_level == EvidenceLevel.L1
    ):
        return EvidenceLevel.L1
    return EvidenceLevel.L0


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds"
    )


def verify(
    bundle: Signature,
    reference: Signature,
    probe_set: ProbeSet,
    thresholds: Thresholds,
    alternatives: list[Signature] | None = None,
) -> Verdict:
    """Verify mode, spec section 8."""
    distance, used = aggregate_distance(bundle, reference, probe_set)
    level = effective_level(bundle, reference)
    if distance is None:
        outcome = Outcome.INCONCLUSIVE
    elif distance < thresholds.t_same:
        outcome = Outcome.CONFIRMED
    elif distance > thresholds.t_diff:
        outcome = Outcome.REFUTED
    else:
        outcome = Outcome.INCONCLUSIVE

    best_match: ModelReference | None = None
    best_grade = None
    refs = [signature_ref(reference)]
    if outcome == Outcome.REFUTED and alternatives:
        best = None
        for alt in alternatives:
            d, _ = aggregate_distance(bundle, alt, probe_set)
            if d is not None and d < thresholds.t_same:
                if best is None or d < best[0]:
                    best = (d, alt)
        if best is not None:
            best_match = best[1].model
            best_grade = best[1].provenance.grade
            refs.append(signature_ref(best[1]))

    return Verdict(
        mode="verify",
        claim=reference.model,
        outcome=outcome,
        evidence_level=level,
        aggregate_distance=distance,
        thresholds=thresholds,
        best_match=best_match,
        best_match_grade=best_grade,
        probes_used=used,
        probe_set_version=bundle.probe_set_version,
        signature_refs=refs,
        generated_on=_now(),
    )


def identify(
    bundle: Signature,
    registry: list[Signature],
    probe_set: ProbeSet,
    thresholds: Thresholds,
) -> Verdict:
    """Identify mode, spec section 8."""
    best: tuple[float, Signature] | None = None
    used_best = 0
    for sig in registry:
        if sig.probe_set_version != bundle.probe_set_version:
            continue
        d, used = aggregate_distance(bundle, sig, probe_set)
        if d is None:
            continue
        if best is None or d < best[0]:
            best = (d, sig)
            used_best = used

    if best is None or best[0] > thresholds.t_diff:
        return Verdict(
            mode="identify",
            outcome=Outcome.UNKNOWN_MODEL,
            evidence_level=bundle.evidence_level,
            aggregate_distance=best[0] if best else None,
            thresholds=thresholds,
            probes_used=used_best,
            probe_set_version=bundle.probe_set_version,
            signature_refs=[signature_ref(best[1])] if best else [],
            generated_on=_now(),
        )

    distance, sig = best
    outcome = (
        Outcome.CONFIRMED if distance < thresholds.t_same else Outcome.INCONCLUSIVE
    )
    return Verdict(
        mode="identify",
        outcome=outcome,
        evidence_level=effective_level(bundle, sig),
        aggregate_distance=distance,
        thresholds=thresholds,
        best_match=sig.model,
        best_match_grade=sig.provenance.grade,
        probes_used=used_best,
        probe_set_version=bundle.probe_set_version,
        signature_refs=[signature_ref(sig)],
        generated_on=_now(),
    )
