"""CI validation of probe sets and registry entries (spec sections 4 and 9)."""

import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from modelscry.models import ProbeSet, ProvenanceGrade, Signature  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
errors: list[str] = []

for path in sorted((ROOT / "probes").glob("*.json")):
    ps = ProbeSet.model_validate_json(path.read_text(encoding="utf-8"))
    canonical = json.dumps(
        json.loads(path.read_text(encoding="utf-8"))["probes"],
        sort_keys=True,
        separators=(",", ":"),
    )
    expected = "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
    if ps.content_hash != expected:
        errors.append(f"{path.name}: content_hash mismatch")
    ids = [p.id for p in ps.probes]
    if len(ids) != len(set(ids)):
        errors.append(f"{path.name}: duplicate probe ids")

for path in sorted((ROOT / "registry").glob("*.json")):
    sig = Signature.model_validate_json(path.read_text(encoding="utf-8"))
    if sig.provenance.grade == ProvenanceGrade.A:
        if not sig.model.weights_hash or sig.provenance.runs < 3:
            errors.append(f"{path.name}: grade A requires weights_hash and runs >= 3")
    if sig.provenance.grade == ProvenanceGrade.C:
        if not sig.model.observed_as or not sig.model.observed_at:
            errors.append(f"{path.name}: grade C requires observed_as and observed_at")

if errors:
    print("\n".join(errors))
    sys.exit(1)
print("all artifacts valid")
