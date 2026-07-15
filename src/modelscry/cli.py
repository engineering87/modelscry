"""modelscry command line interface.

Verbs: fingerprint, verify, identify, calibrate. See spec/SIGNATURE_SPEC.md
for artifact semantics."""

from __future__ import annotations

import pathlib
import sys

import typer

from .models import (
    ModelReference,
    Precision,
    ProbeSet,
    Signature,
    Thresholds,
)
from .matching import identify as identify_fn
from .matching import verify as verify_fn
from .runner import OpenAICompatibleClient, run_probe_set

app = typer.Typer(
    add_completion=False,
    help="Verify and identify LLM serving configurations from behavioral signatures.",
)


def _load_probe_set(path: pathlib.Path) -> ProbeSet:
    return ProbeSet.model_validate_json(path.read_text(encoding="utf-8"))


def _load_signature(path: pathlib.Path) -> Signature:
    return Signature.model_validate_json(path.read_text(encoding="utf-8"))


def _load_thresholds(path: pathlib.Path) -> Thresholds:
    t = Thresholds.model_validate_json(path.read_text(encoding="utf-8"))
    if "example" in path.name or "placeholder" in t.calibration_dataset:
        typer.echo(
            "warning: thresholds artifact is a development placeholder; "
            "verdicts produced with it are nonconforming (spec 7.3)",
            err=True,
        )
    return t


def _parse_claim(claim: str) -> ModelReference:
    """Parse 'family/variant@precision[+engine]', e.g.
    'llama-3.1/8b-instruct@q4_k_m+llama.cpp'."""
    engine = "unknown"
    if "+" in claim:
        claim, engine = claim.rsplit("+", 1)
    precision = "unknown"
    if "@" in claim:
        claim, precision = claim.rsplit("@", 1)
    if "/" not in claim:
        raise typer.BadParameter(
            "claim must be family/variant@precision[+engine]"
        )
    family, variant = claim.split("/", 1)
    import datetime

    return ModelReference(
        family=family,
        variant=variant,
        precision=Precision(precision),
        engine=engine,
        observed_at=datetime.date.today().isoformat(),
    )


@app.command()
def fingerprint(
    endpoint: str = typer.Option(..., help="Base URL of the OpenAI-compatible API"),
    model: str = typer.Option(..., help="Model name to request from the endpoint"),
    claim: str = typer.Option(..., help="family/variant@precision[+engine]"),
    probe_set: pathlib.Path = typer.Option(..., exists=True),
    output: pathlib.Path = typer.Option(...),
    api_key: str = typer.Option(None, envvar="MODELSCRY_API_KEY"),
):
    """Collect evidence from an endpoint and write a signature or bundle."""
    ps = _load_probe_set(probe_set)
    client = OpenAICompatibleClient(endpoint, model, api_key)
    try:
        bundle = run_probe_set(client, ps, _parse_claim(claim))
    finally:
        client.close()
    output.write_text(
        bundle.model_dump_json(indent=2, exclude_none=True), encoding="utf-8"
    )
    typer.echo(f"wrote {output} (evidence level {bundle.evidence_level.value})")


@app.command()
def verify(
    endpoint: str = typer.Option(..., help="Base URL of the OpenAI-compatible API"),
    model: str = typer.Option(..., help="Model name to request from the endpoint"),
    reference: pathlib.Path = typer.Option(
        ..., exists=True, help="Reference signature for the claimed configuration"
    ),
    probe_set: pathlib.Path = typer.Option(..., exists=True),
    thresholds: pathlib.Path = typer.Option(..., exists=True),
    registry: pathlib.Path = typer.Option(
        None, help="Optional registry directory for best-match on refutation"
    ),
    api_key: str = typer.Option(None, envvar="MODELSCRY_API_KEY"),
):
    """Verify that an endpoint serves the configuration of the reference
    signature. Exit code 0 on confirmed, 1 on refuted, 2 on inconclusive."""
    ps = _load_probe_set(probe_set)
    ref = _load_signature(reference)
    th = _load_thresholds(thresholds)
    client = OpenAICompatibleClient(endpoint, model, api_key)
    try:
        bundle = run_probe_set(client, ps, ref.model)
    finally:
        client.close()
    alternatives = []
    if registry:
        alternatives = [
            _load_signature(p) for p in sorted(registry.glob("*.json"))
        ]
    verdict = verify_fn(bundle, ref, ps, th, alternatives)
    typer.echo(verdict.model_dump_json(indent=2, exclude_none=True))
    sys.exit({"confirmed": 0, "refuted": 1}.get(verdict.outcome.value, 2))


@app.command()
def identify(
    bundle: pathlib.Path = typer.Option(
        ..., exists=True, help="Evidence bundle produced by fingerprint"
    ),
    registry: pathlib.Path = typer.Option(..., exists=True),
    probe_set: pathlib.Path = typer.Option(..., exists=True),
    thresholds: pathlib.Path = typer.Option(..., exists=True),
):
    """Compare an evidence bundle against a registry of signatures."""
    ps = _load_probe_set(probe_set)
    th = _load_thresholds(thresholds)
    b = _load_signature(bundle)
    sigs = [_load_signature(p) for p in sorted(registry.glob("*.json"))]
    verdict = identify_fn(b, sigs, ps, th)
    typer.echo(verdict.model_dump_json(indent=2, exclude_none=True))


@app.command()
def calibrate():
    """Produce noise-floor calibration data (not implemented in 0.1)."""
    typer.echo(
        "calibrate is not implemented in 0.1. The calibration protocol is "
        "defined in spec section 7.3; the campaign scripts will land in "
        "calibration/ together with the first published dataset.",
        err=True,
    )
    raise typer.Exit(code=3)


if __name__ == "__main__":
    app()
