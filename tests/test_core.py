import math

from modelscry.distances import (
    divergence_index_tokens,
    kl_symmetric,
    probe_distance,
    rank_biased_overlap,
    rank_distance,
)
from modelscry.matching import aggregate_distance, identify, verify
from modelscry.models import (
    EvidenceLevel,
    EvidenceRecord,
    ModelReference,
    Outcome,
    Precision,
    Probe,
    ProbeCategory,
    ProbeSet,
    Provenance,
    ProvenanceGrade,
    Signature,
    Thresholds,
    TokenLogprob,
)


def tl(pairs):
    return [TokenLogprob(token=t, logprob=lp) for t, lp in pairs]


def make_sig(records, precision=Precision.Q4_K_M, level=EvidenceLevel.L1):
    return Signature(
        probe_set_version="0.1.0",
        model=ModelReference(
            family="testfam",
            variant="1b",
            precision=precision,
            engine="llama.cpp",
            weights_hash="sha256:abc",
        ),
        provenance=Provenance(
            grade=ProvenanceGrade.A, generated_by="test", generated_on="2026-07-15"
        ),
        evidence_level=level,
        evidence=records,
    )


PROBE_SET = ProbeSet(
    probe_set_version="0.1.0",
    probes=[
        Probe(id="p1", category=ProbeCategory.NEXT_TOKEN, messages=[], weight=1.0),
        Probe(id="p2", category=ProbeCategory.NEXT_TOKEN, messages=[], weight=1.0),
    ],
)

THRESHOLDS = Thresholds(
    probe_set_version="0.1.0",
    evidence_level=EvidenceLevel.L1,
    t_same=0.05,
    t_diff=0.20,
    calibration_dataset="placeholder",
)


def test_kl_identical_is_zero():
    a = tl([(" the", -0.3), (" a", -1.8), (" an", -2.5)])
    assert kl_symmetric(a, a) == 0.0


def test_kl_symmetric_property():
    a = tl([(" the", -0.3), (" a", -1.8), (" an", -2.5)])
    b = tl([(" the", -0.5), (" a", -1.2), (" an", -2.9)])
    assert math.isclose(kl_symmetric(a, b), kl_symmetric(b, a))
    assert kl_symmetric(a, b) > 0.0


def test_kl_small_intersection_returns_none():
    a = tl([(" x", -0.1), (" y", -1.0)])
    b = tl([(" z", -0.1), (" w", -1.0)])
    assert kl_symmetric(a, b) is None


def test_rbo_identical_ranking_is_one():
    a = tl([(" the", -0.3), (" a", -1.8), (" an", -2.5)])
    assert math.isclose(rank_biased_overlap(a, a), 1.0)
    assert math.isclose(rank_distance(a, a), 0.0)


def test_rbo_disjoint_is_zero():
    a = tl([(" x", -0.1), (" y", -1.0)])
    b = tl([(" z", -0.1), (" w", -1.0)])
    assert rank_biased_overlap(a, b) == 0.0


def test_divergence_tokens():
    a = [tl([(" A", -0.1)]), tl([(" B", -0.1)]), tl([(" C", -0.1)])]
    b = [tl([(" A", -0.2)]), tl([(" B", -0.2)]), tl([(" D", -0.2)])]
    assert math.isclose(divergence_index_tokens(a, a), 0.0)
    assert math.isclose(divergence_index_tokens(a, b), 1.0 - 2.0 / 3.0)


def test_probe_distance_errors_excluded():
    ok = EvidenceRecord(probe_id="p1", top_logprobs=tl([(" a", -0.1), (" b", -1.0), (" c", -2.0)]))
    bad = EvidenceRecord(probe_id="p1", error="timeout")
    assert probe_distance(ok, bad) is None


def _records(shift: float):
    base = [(" the", -0.3), (" a", -1.8), (" an", -2.5), (" this", -3.1)]
    shifted = [(t, lp - shift * i) for i, (t, lp) in enumerate(base)]
    return [
        EvidenceRecord(probe_id="p1", top_logprobs=tl(shifted)),
        EvidenceRecord(probe_id="p2", top_logprobs=tl(shifted)),
    ]


def test_verify_confirmed_on_self():
    ref = make_sig(_records(0.0))
    bundle = make_sig(_records(0.0))
    v = verify(bundle, ref, PROBE_SET, THRESHOLDS)
    assert v.outcome == Outcome.CONFIRMED
    assert math.isclose(v.aggregate_distance, 0.0, abs_tol=1e-9)
    assert v.probes_used == 2


def _reordered_records():
    reordered = [(" this", -0.2), (" an", -1.1), (" a", -2.4), (" the", -3.6)]
    return [
        EvidenceRecord(probe_id="p1", top_logprobs=tl(reordered)),
        EvidenceRecord(probe_id="p2", top_logprobs=tl(reordered)),
    ]


def test_verify_refuted_on_reordered_distribution():
    ref = make_sig(_records(0.0))
    bundle = make_sig(_reordered_records())
    v = verify(bundle, ref, PROBE_SET, THRESHOLDS)
    assert v.outcome == Outcome.REFUTED


def test_identify_picks_nearest_and_unknown():
    ref_q4 = make_sig(_records(0.0), precision=Precision.Q4_K_M)
    ref_q8 = make_sig(_records(1.5), precision=Precision.Q8_0)
    bundle = make_sig(_records(0.01))
    v = identify(bundle, [ref_q8, ref_q4], PROBE_SET, THRESHOLDS)
    assert v.best_match is not None
    assert v.best_match.precision == Precision.Q4_K_M

    far = make_sig(
        [
            EvidenceRecord(probe_id="p1", top_logprobs=tl([(" z", -0.1), (" q", -1.0), (" k", -2.0)])),
            EvidenceRecord(probe_id="p2", top_logprobs=tl([(" z", -0.1), (" q", -1.0), (" k", -2.0)])),
        ]
    )
    v2 = identify(far, [ref_q4], PROBE_SET, THRESHOLDS)
    assert v2.outcome == Outcome.UNKNOWN_MODEL


def test_probe_set_version_mismatch_raises():
    ref = make_sig(_records(0.0))
    bundle = make_sig(_records(0.0))
    bundle.probe_set_version = "9.9.9"
    try:
        aggregate_distance(bundle, ref, PROBE_SET)
        assert False, "expected ValueError"
    except ValueError:
        pass
