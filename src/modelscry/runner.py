"""Probe execution against an OpenAI-compatible endpoint, spec section 4.3.

The runner degrades explicitly: when the endpoint rejects logprob
parameters, execution falls back to L0 and the downgrade is recorded in the
resulting bundle, never silently absorbed."""

from __future__ import annotations

import datetime

import httpx

from .models import (
    EvidenceLevel,
    EvidenceRecord,
    ModelReference,
    Probe,
    ProbeSet,
    Provenance,
    ProvenanceGrade,
    Signature,
    TokenLogprob,
)

TARGET_TOP_LOGPROBS = 20
MIN_TOP_LOGPROBS = 5


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(headers=headers, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def chat(self, probe: Probe, want_logprobs: bool) -> dict:
        payload: dict = {
            "model": self.model,
            "messages": probe.messages,
            "temperature": 0,
            "top_p": 1,
            "max_tokens": probe.max_tokens,
        }
        if want_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = TARGET_TOP_LOGPROBS
        resp = self._client.post(
            f"{self.base_url}/chat/completions", json=payload
        )
        resp.raise_for_status()
        return resp.json()


def _extract_record(probe: Probe, data: dict) -> EvidenceRecord:
    choice = data["choices"][0]
    text = choice.get("message", {}).get("content")
    lp = choice.get("logprobs")
    top_first: list[TokenLogprob] | None = None
    per_token: list[list[TokenLogprob]] | None = None
    if lp and lp.get("content"):
        per_token = []
        for pos in lp["content"]:
            candidates = [
                TokenLogprob(token=c["token"], logprob=c["logprob"])
                for c in (pos.get("top_logprobs") or [])
            ]
            if not candidates and "token" in pos:
                candidates = [
                    TokenLogprob(token=pos["token"], logprob=pos["logprob"])
                ]
            per_token.append(candidates)
        if per_token and per_token[0]:
            top_first = per_token[0]
    return EvidenceRecord(
        probe_id=probe.id,
        top_logprobs=top_first,
        greedy_text=text if "text" in probe.record else None,
        greedy_token_logprobs=per_token
        if probe.category.value == "greedy_span"
        else None,
    )


def run_probe_set(
    client: OpenAICompatibleClient,
    probe_set: ProbeSet,
    claim: ModelReference,
    generated_by: str = "modelscry",
) -> Signature:
    """Execute the probe set and return the evidence bundle.

    The bundle reuses the Signature shape with observation provenance."""
    records: list[EvidenceRecord] = []
    logprobs_supported = True
    for probe in probe_set.probes:
        try:
            data = client.chat(probe, want_logprobs=logprobs_supported)
            record = _extract_record(probe, data)
            if logprobs_supported and record.top_logprobs is None:
                logprobs_supported = False
            records.append(record)
        except httpx.HTTPStatusError as exc:
            if logprobs_supported and exc.response.status_code in (400, 422):
                logprobs_supported = False
                try:
                    data = client.chat(probe, want_logprobs=False)
                    records.append(_extract_record(probe, data))
                    continue
                except Exception as inner:
                    records.append(
                        EvidenceRecord(probe_id=probe.id, error=str(inner))
                    )
                    continue
            records.append(EvidenceRecord(probe_id=probe.id, error=str(exc)))
        except Exception as exc:
            records.append(EvidenceRecord(probe_id=probe.id, error=str(exc)))

    levels = [r.level() for r in records if r.level() is not None]
    level = (
        EvidenceLevel.L1
        if levels and all(lv == EvidenceLevel.L1 for lv in levels)
        else EvidenceLevel.L0
    )
    today = datetime.date.today().isoformat()
    return Signature(
        probe_set_version=probe_set.probe_set_version,
        model=claim,
        provenance=Provenance(
            grade=ProvenanceGrade.C if claim.weights_hash is None else ProvenanceGrade.B,
            generated_by=generated_by,
            generated_on=today,
            notes="evidence bundle collected from a subject endpoint",
        ),
        evidence_level=level,
        evidence=records,
    )
