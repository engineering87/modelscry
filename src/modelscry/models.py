"""Data models for MODELSCRY artifacts.

These models are the normative reference for the JSON Schemas published in
``spec/schemas``. Field semantics are defined in ``spec/SIGNATURE_SPEC.md``;
this module intentionally adds no behavior beyond validation.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, model_validator

SPEC_VERSION = "0.1.0"


class Precision(str, Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    FP8 = "fp8"
    INT8 = "int8"
    Q8_0 = "q8_0"
    Q6_K = "q6_k"
    Q5_K_M = "q5_k_m"
    Q5_K_S = "q5_k_s"
    Q4_K_M = "q4_k_m"
    Q4_K_S = "q4_k_s"
    Q4_0 = "q4_0"
    Q3_K_M = "q3_k_m"
    Q2_K = "q2_k"
    AWQ_4BIT = "awq-4bit"
    GPTQ_4BIT = "gptq-4bit"
    NVFP4 = "nvfp4"
    MXFP4 = "mxfp4"
    UNKNOWN = "unknown"


class EvidenceLevel(str, Enum):
    L1 = "L1"
    L0 = "L0"


class ProvenanceGrade(str, Enum):
    A = "A"
    B = "B"
    C = "C"


class ModelReference(BaseModel):
    """Spec section 3."""

    family: str
    variant: str
    precision: Precision = Precision.UNKNOWN
    engine: str = "unknown"
    engine_version: Optional[str] = None
    weights_uri: Optional[str] = None
    weights_hash: Optional[str] = None
    observed_as: Optional[str] = None
    observed_at: Optional[str] = None

    @model_validator(mode="after")
    def _observed_at_required_without_hash(self) -> "ModelReference":
        if self.weights_hash is None and self.observed_at is None:
            raise ValueError(
                "observed_at is required when weights_hash is absent (spec 3)"
            )
        return self

    def identity_key(self) -> tuple[str, str, str, str]:
        """Spec section 3.2: identity rule."""
        return (self.family, self.variant, self.precision.value, self.engine)


class Provenance(BaseModel):
    """Spec section 5.1."""

    grade: ProvenanceGrade
    generated_by: str
    generated_on: str
    hardware: Optional[str] = None
    runs: int = 1
    notes: str = ""


class TokenLogprob(BaseModel):
    token: str
    logprob: float


class EvidenceRecord(BaseModel):
    """One record per probe, spec section 5."""

    probe_id: str
    top_logprobs: Optional[list[TokenLogprob]] = None
    greedy_text: Optional[str] = None
    greedy_token_logprobs: Optional[list[list[TokenLogprob]]] = None
    error: Optional[str] = None

    def level(self) -> Optional[EvidenceLevel]:
        if self.error is not None:
            return None
        if self.top_logprobs or self.greedy_token_logprobs:
            return EvidenceLevel.L1
        if self.greedy_text is not None:
            return EvidenceLevel.L0
        return None


class Dispersion(BaseModel):
    runs: int
    per_probe_kl_self: dict[str, float] = Field(default_factory=dict)


class Signature(BaseModel):
    """Spec section 5. An evidence bundle shares this shape; a bundle is a
    Signature whose provenance describes an observation of a subject
    endpoint rather than a controlled reference run."""

    modelscry: str = SPEC_VERSION
    probe_set_version: str
    model: ModelReference
    provenance: Provenance
    evidence_level: EvidenceLevel
    evidence: list[EvidenceRecord]
    dispersion: Optional[Dispersion] = None

    def records_by_probe(self) -> dict[str, EvidenceRecord]:
        return {r.probe_id: r for r in self.evidence if r.error is None}


class ProbeCategory(str, Enum):
    NEXT_TOKEN = "next_token"
    GREEDY_SPAN = "greedy_span"
    EDGE_CASE = "edge_case"


class Probe(BaseModel):
    """Spec section 4.2."""

    id: str
    category: ProbeCategory
    messages: list[dict]
    max_tokens: int = 1
    record: list[str] = Field(default_factory=lambda: ["top_logprobs"])
    weight: float = 1.0


class ProbeSet(BaseModel):
    """Spec section 4.1."""

    probe_set_version: str
    spec_version: str = SPEC_VERSION
    probes: list[Probe]
    content_hash: Optional[str] = None


class Thresholds(BaseModel):
    """Spec section 7.3. Shipped as a calibration artifact, never hardcoded."""

    probe_set_version: str
    evidence_level: EvidenceLevel
    t_same: float
    t_diff: float
    calibration_dataset: str

    @model_validator(mode="after")
    def _ordered(self) -> "Thresholds":
        if not self.t_same < self.t_diff:
            raise ValueError("t_same must be strictly below t_diff (spec 7.3)")
        return self


class Outcome(str, Enum):
    CONFIRMED = "confirmed"
    REFUTED = "refuted"
    INCONCLUSIVE = "inconclusive"
    UNKNOWN_MODEL = "unknown_model"


class Verdict(BaseModel):
    """Spec section 8."""

    mode: str
    claim: Optional[ModelReference] = None
    outcome: Outcome
    evidence_level: EvidenceLevel
    aggregate_distance: Optional[float] = None
    thresholds: Thresholds
    best_match: Optional[ModelReference] = None
    best_match_grade: Optional[ProvenanceGrade] = None
    probes_used: int = 0
    probe_set_version: str
    signature_refs: list[str] = Field(default_factory=list)
    generated_on: str
