# Signature registry

One JSON file per (family, variant, precision, engine) combination,
conforming to `spec/schemas/signature.schema.json`.

The registry is optional infrastructure: the `verify` workflow is fully
functional against a locally generated reference signature and an empty
registry (spec section 9). Contributions are welcome through pull requests;
CI validates schema conformance, probe set version, provenance metadata,
and near-duplicate distance. See CONTRIBUTING.md for the contribution
contract and the provenance grading rules.

Naming convention: `<family>__<variant>__<precision>__<engine>.json`.
