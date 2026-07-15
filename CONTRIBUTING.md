# Contributing

Contributions are welcome in three areas, with different contracts.

## Code

Standard flow: fork, branch, pull request. Requirements: `pytest` green,
`ruff check` clean, and no change to `src/modelscry/models.py` without the
corresponding regeneration of `spec/schemas/` (`python scripts/export_schemas.py`).
Changes that alter comparison semantics require a spec change in the same
pull request.

## Signatures (registry)

A signature contribution is a single JSON file under `registry/`, named
`<family>__<variant>__<precision>__<engine>.json`. CI validates:

1. conformance to `spec/schemas/signature.schema.json`;
2. `probe_set_version` equal to the current probe set;
3. provenance completeness: grade A requires `weights_hash` and `runs >= 3`;
   grade C requires `observed_as` and `observed_at`;
4. near-duplicate distance against existing entries for a different model
   reference, which is flagged for maintainer review.

Signatures must be mechanically reproducible: state the exact weights
artifact, engine version, and command line in the provenance notes.

## Specification

Spec changes go through an issue first. Probe set changes are the most
sensitive category: a reworded or removed probe is a major probe set version
and invalidates cross-version comparison for the whole registry (spec 4.5).
The bar for such changes is correspondingly high.

## Style

Documentation and code comments use declarative prose, no contractions, and
the Oxford comma.
