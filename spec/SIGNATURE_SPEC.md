# LLM Fingerprint Signature Specification

**Spec ID:** MODELSCRY-SPEC
**Version:** 0.1.0 (draft)
**Status:** Draft for review
**License:** CC-BY 4.0 (specification text), MIT (reference implementation)
**Project name:** modelscry

---

## 1. Purpose and scope

This specification defines an open, language-neutral format for the behavioral signature of a large language model served through an OpenAI-compatible API, together with the probing protocol that produces it and the comparison procedure that consumes it.

The primary use case is **claim verification**: given an endpoint that declares "this is model M at precision Q on engine E", a verifier generates or obtains the reference signature for (M, Q, E), collects evidence from the endpoint using the standard probe set, and obtains a reproducible verdict on whether the claim holds. Claim verification requires no catalog of third-party signatures; the verifier can generate the reference signature locally from publicly available weights.

The secondary use case is **closed-set identification**: given an endpoint with no claim, the collected evidence is compared against all signatures in a registry, and the closest candidate is returned with a calibrated confidence, or the verdict "unknown model" is returned when no candidate is close enough.

### 1.1 Non-goals

The following are explicitly out of scope for this version of the specification:

- **Passive attribution.** Attributing a corpus of already-generated text to a model, without query access to an endpoint, is a different problem with materially weaker guarantees and is not covered.
- **Adversarial provers.** A provider that detects the probe set and answers probes with a different model than it uses for regular traffic defeats this protocol by design. The protocol certifies cooperative or unaware endpoints; it does not certify sophisticated adversaries. See Section 11.
- **Per-response guarantees.** A verdict applies to an endpoint at a point in time, on a sampling basis. It does not certify any individual response outside the probing session.
- **Watermarking, provenance of training data, and model ownership disputes.**

### 1.2 Design principles

1. **Verify-first.** Every normative requirement is evaluated against the claim-verification use case. Identification inherits from it.
2. **Reproducibility.** Given the same probe set version, the same signature, and the same evidence bundle, the comparison procedure MUST produce the same verdict on any conforming implementation.
3. **Declared evidence strength.** A verdict always states which evidence level supported it. A weaker level is never silently substituted for a stronger one.
4. **Immutable references.** A signature generated from weights with a verifiable content hash never expires. Only probe set version changes invalidate signatures, and they do so explicitly.

---

## 2. Terminology

The key words MUST, MUST NOT, SHOULD, SHOULD NOT, and MAY are to be interpreted as described in RFC 2119.

- **Subject endpoint.** The API endpoint under examination.
- **Claim.** The declared identity of the model behind the subject endpoint, expressed as a model reference (Section 4).
- **Reference signature.** A signature generated under controlled conditions from a known model, used as the ground truth in a comparison.
- **Evidence bundle.** The raw material collected from a subject endpoint by executing the probe set. An evidence bundle has the same evidence structure as a signature but carries observation provenance instead of reference provenance.
- **Probe.** A single, fully specified request whose response contributes evidence.
- **Probe set.** A versioned, ordered collection of probes. The probe set is part of this specification.
- **Evidence level.** The strength class of collected evidence: L1 (token log-probabilities) or L0 (greedy text only). See Section 6.
- **Verdict.** The structured output of a comparison (Section 8).

---

## 3. Model reference

Every signature, claim, and verdict identifies a model with a structured reference. The reference is the compound key of the registry.

| Field | Type | Required | Description |
|---|---|---|---|
| `family` | string | yes | Model family in lowercase, e.g. `llama-3.1`, `qwen2.5`, `mistral` |
| `variant` | string | yes | Size and variant, e.g. `70b-instruct` |
| `precision` | string | yes | Serving precision, from the controlled vocabulary in 3.1 |
| `engine` | string | yes | Serving engine identifier, e.g. `llama.cpp`, `vllm`, `unknown` |
| `engine_version` | string | no | Engine version string as reported or as installed |
| `weights_uri` | string | no | Canonical source of the weights, e.g. a Hugging Face repository path |
| `weights_hash` | string | no | Content hash of the weight artifact, prefixed with the algorithm, e.g. `sha256:...` |
| `observed_as` | string | no | For API-only models, the public model name under which the behavior was observed, e.g. `gpt-4o-2024-08-06` |
| `observed_at` | string (ISO 8601 date) | conditional | REQUIRED when `weights_hash` is absent |

### 3.1 Precision vocabulary

The `precision` field MUST take one of the following values: `fp32`, `fp16`, `bf16`, `fp8`, `int8`, `q8_0`, `q6_k`, `q5_k_m`, `q5_k_s`, `q4_k_m`, `q4_k_s`, `q4_0`, `q3_k_m`, `q2_k`, `awq-4bit`, `gptq-4bit`, `nvfp4`, `mxfp4`, `unknown`, or a value registered through the extension procedure in Section 10. Implementations MUST treat unrecognized values as `unknown` for comparison purposes and MUST NOT fail on them.

### 3.2 Identity rule

Two signatures describe the same serving configuration if and only if `family`, `variant`, `precision`, and `engine` are all equal. `engine_version` differences within the same engine are treated as calibration variance, not as identity differences, unless calibration data (Section 7) demonstrates otherwise for a specific engine pair.

---

## 4. Probe set

### 4.1 Structure

A probe set is a JSON document with the following top-level fields:

| Field | Type | Description |
|---|---|---|
| `probe_set_version` | string (semver) | Version of the probe set, independent of the spec version |
| `spec_version` | string (semver) | Minimum spec version this probe set conforms to |
| `probes` | array of Probe | Ordered list of probes |
| `content_hash` | string | SHA-256 over the canonical JSON serialization of `probes` |

Two evidence artifacts are comparable if and only if their `probe_set_version` values are equal. Implementations MUST refuse to compare artifacts across probe set versions.

### 4.2 Probe object

| Field | Type | Description |
|---|---|---|
| `id` | string | Stable identifier, unique within the probe set, e.g. `p017` |
| `category` | string | One of `next_token`, `greedy_span`, `edge_case` |
| `messages` | array | Chat messages in OpenAI format; system message absent unless the probe requires one |
| `max_tokens` | integer | Generation budget for this probe |
| `record` | array of string | Which observations to record: any of `top_logprobs`, `text` |

### 4.3 Generation parameters

All probes MUST be executed with `temperature: 0`, `top_p: 1`, no frequency or presence penalties, and `logprobs` enabled with the maximum `top_logprobs` the endpoint accepts (target 20, minimum 5 for L1 evidence). When the endpoint rejects logprob parameters, the runner MUST fall back to L0 and record the downgrade in the evidence bundle.

### 4.4 Probe categories and design intent

**`next_token` probes** (target share: ~60% of the set) elicit a single-token continuation at positions where the reference model's next-token distribution has moderate entropy. High-entropy positions maximize sensitivity to rounding perturbations introduced by quantization, because small logit shifts reorder closely ranked candidates. Each probe records the top-k log-probabilities of the first generated token.

**`greedy_span` probes** (target share: ~30%) request a greedy continuation of 32 to 64 tokens from a fixed prompt. The recorded evidence is the token sequence and, at L1, the per-token top-k log-probabilities. The index of the first divergent token between two runs is a high-signal feature, because quantization error compounds along the sequence.

**`edge_case` probes** (target share: ~10%) exercise behaviors known to separate families and versions rather than precisions: tokenizer-sensitive inputs, rare Unicode, arithmetic in unusual bases, and instruction-conflict prompts. They exist chiefly for the identification use case and for L0 fallback.

The initial probe set (`probe_set_version 1.0.0`) is published in `probes/` of the reference repository. Probe wording is part of the specification: rewording a probe is a probe set version change.

### 4.5 Probe set evolution policy

The probe set changes rarely and deliberately. A new minor version MAY add probes; comparisons use the intersection of probe ids and remain valid. A new major version MAY remove or reword probes and invalidates cross-version comparison. Registry signatures MUST be mechanically regenerable: given `weights_hash`, the serving configuration, and a probe set version, the signature is reproducible by script without human judgment.

---

## 5. Signature format

A signature is a JSON document:

```json
{
  "modelscry": "0.1.0",
  "probe_set_version": "1.0.0",
  "model": {
    "family": "llama-3.1",
    "variant": "8b-instruct",
    "precision": "q4_k_m",
    "engine": "llama.cpp",
    "engine_version": "b4521",
    "weights_uri": "hf:bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
    "weights_hash": "sha256:9f2a...c41",
    "observed_at": null
  },
  "provenance": {
    "grade": "A",
    "generated_by": "modelscry fingerprint 0.1.0",
    "generated_on": "2026-07-20",
    "hardware": "1x RTX 4090, driver 560.xx",
    "runs": 3,
    "notes": ""
  },
  "evidence_level": "L1",
  "evidence": [
    {
      "probe_id": "p001",
      "top_logprobs": [
        { "token": " the", "logprob": -0.312 },
        { "token": " a",   "logprob": -1.775 }
      ],
      "greedy_text": null,
      "greedy_token_ids": null
    }
  ],
  "dispersion": {
    "runs": 3,
    "per_probe_kl_self": { "p001": 0.0004 }
  }
}
```

Normative notes:

- `evidence` MUST contain one record per probe in the probe set, in probe set order. A record for a failed probe carries an `error` field and is excluded from comparison by both sides.
- `dispersion` is RECOMMENDED for reference signatures: the same configuration is fingerprinted `runs` >= 3 times and the self-distance per probe is recorded. Self-dispersion feeds threshold calibration (Section 7).
- Token strings are recorded as returned by the API. Comparison aligns candidates by token string, not by token id, because token ids are not stable across engines. Records MAY additionally carry token ids for same-engine comparisons.
- The canonical serialization for hashing is JSON with sorted keys, UTF-8, and no insignificant whitespace.

### 5.1 Provenance grades

| Grade | Meaning |
|---|---|
| A | Generated from weights with a recorded `weights_hash`, on hardware and engine stated in provenance, with `runs` >= 3 |
| B | Generated from weights without a verifiable hash, or with `runs` < 3 |
| C | Observed against a third-party API; `observed_as` and `observed_at` REQUIRED; inherently perishable |

A registry MUST store the grade and MUST surface it in every verdict that uses the signature.

---

## 6. Evidence levels

**L1 (log-probability evidence).** Available when the endpoint returns `top_logprobs`. L1 supports both family/variant discrimination and precision discrimination. L1 is REQUIRED for verdicts on precision claims.

**L0 (text evidence).** Greedy output text only. L0 supports family and variant discrimination with reduced power and does not support precision discrimination between adjacent quantizations. A verdict produced from L0 MUST carry `evidence_level: "L0"` and MUST NOT express any conclusion about precision beyond `unknown`.

An evidence bundle records the level actually achieved per probe; the bundle level is the minimum across probes used in the comparison.

---

## 7. Comparison procedure

### 7.1 Per-probe distances

For each probe id present in both artifacts, implementations compute:

- **D_kl** (L1, `next_token` and `greedy_span` first tokens): symmetrized KL divergence over the intersection of top-k candidate token strings, with probability mass renormalized over the intersection. If the intersection contains fewer than 3 candidates, the probe contributes D_rank only.
- **D_rank** (L1): 1 minus the rank-overlap coefficient (rank-biased overlap, p = 0.9) between the two candidate rankings.
- **D_div** (`greedy_span`, L1 or L0): 1 - (i / N) where i is the index of the first divergent token and N is the compared span length. Identical spans give D_div = 0.
- **D_text** (`edge_case`, L0): binary or scaled behavioral match per probe, as defined in the probe metadata.

### 7.2 Aggregation

The aggregate distance between an evidence bundle and a signature is the weighted mean of per-probe distances, with weights fixed by the probe set document. Implementations MUST use the published weights; weights are part of the probe set version.

### 7.3 Calibration and thresholds

Decision thresholds are not constants of this specification; they are derived from published calibration data and shipped as a versioned artifact (`calibration/thresholds-<probe_set_version>.json`) containing, for each evidence level:

- `t_same`: the aggregate distance below which the configurations are considered identical, set from the observed self-dispersion distribution (same model, same precision, repeated runs, across engines and engine versions) at the 99th percentile;
- `t_diff`: the aggregate distance above which the configurations are considered distinct, set from the observed distribution of nearest distinct pairs (adjacent quantizations of the same model) at the 1st percentile.

Distances between `t_same` and `t_diff` yield the verdict `inconclusive`. The calibration dataset, the scripts that produce it, and the resulting curves MUST be published in the repository; a threshold file without its dataset is nonconforming.

### 7.4 Sequential mode

Implementations MAY execute probes sequentially and stop early when a sequential probability ratio test against `t_same` and `t_diff` reaches significance. Early stopping affects cost, not the verdict semantics; the verdict records the number of probes consumed.

---

## 8. Verdicts

A verdict is a JSON document:

| Field | Type | Description |
|---|---|---|
| `mode` | string | `verify` or `identify` |
| `claim` | ModelReference | Present in verify mode |
| `outcome` | string | `confirmed`, `refuted`, `inconclusive`, `unknown_model` |
| `evidence_level` | string | `L1` or `L0` |
| `aggregate_distance` | number | Distance to the claimed or best-matching signature |
| `thresholds` | object | The `t_same` and `t_diff` values applied, with the calibration artifact version |
| `best_match` | ModelReference + grade | In identify mode, or in verify mode when the claim is refuted and an alternative is closer |
| `probes_used` | integer | Number of probes consumed |
| `probe_set_version` | string | |
| `signature_refs` | array | Hashes of the signatures consulted |
| `generated_on` | string | ISO 8601 timestamp |

Semantics in verify mode: `confirmed` when distance to the claimed signature is below `t_same`; `refuted` when it is above `t_diff`; `inconclusive` otherwise. `refuted` SHOULD be accompanied by `best_match` when any registry signature falls below `t_same`. In identify mode: `unknown_model` when no consulted signature falls below `t_diff`.

A verdict is reproducible: the tuple (evidence bundle, signature set, thresholds artifact) determines it entirely.

---

## 9. Registry entries

A registry is a directory of signature files plus a generated index. A conforming registry:

- MUST validate every entry against the signature schema and the current probe set version in CI;
- MUST record provenance grade and reject grade A claims without a `weights_hash`;
- MUST detect near-duplicates (aggregate distance below `t_same` to an existing entry for a different model reference) and flag them for review, because they indicate either a mislabeled contribution or a genuinely indistinguishable pair, and both are findings;
- SHOULD mark grade C entries older than a stated horizon as `stale` rather than deleting them, because stale observations of commercial APIs document silent model updates.

The registry is optional infrastructure. The verify workflow is fully functional against a locally generated reference signature and an empty registry.

---

## 10. Versioning and extension

The specification, the probe set, the thresholds artifact, and the reference implementation are versioned independently, with declared compatibility: a signature declares `modelscry` and `probe_set_version`; a thresholds artifact declares its `probe_set_version`; a verdict declares all three. New `precision` vocabulary values are added through a pull request against this document and take effect at the next spec minor version.

---

## 11. Security and honesty considerations

**Probe set disclosure.** The probe set is public by design. A provider that fingerprints incoming traffic can recognize probes and route them to the declared model while serving cheaper responses to regular traffic. Mitigations (private probe supersets, paraphrase-jittered probes with wider tolerances) are deferred to future versions and MUST NOT be implied as present. Documentation MUST state that the protocol certifies cooperative or unaware endpoints.

**Middleware interference.** Gateways may inject system prompts, apply caching, or normalize outputs. `edge_case` probes partially detect this; verdicts obtained through unknown middleware SHOULD be labeled by the operator.

**Non-determinism floor.** Same-configuration outputs vary across hardware, drivers, and batching regimes. The calibration procedure exists precisely to measure this floor; implementations MUST NOT ship thresholds without the backing dataset.

**Over-claiming.** The tool certifies model identity and serving precision on a sampling basis at probing time. It does not certify individual responses, continuous behavior between probing sessions, or anything about model quality. README and CLI output MUST reflect this scope.

---

## Appendix A. Initial probe set construction notes (informative)

The v1.0.0 probe set targets 48 probes: 28 `next_token`, 14 `greedy_span`, 6 `edge_case`. Candidate `next_token` prompts are drawn from generic prose openings and filtered by measuring next-token entropy on two unrelated open models; prompts retained are those in the 40th to 90th entropy percentile on both, avoiding degenerate positions (entropy too low: insensitive; entropy too high: unstable under legitimate variance). This filtering procedure is scripted and its inputs are published, so the probe set itself carries reproducible provenance.

## Appendix B. Open questions for v0.2 (informative)

1. Whether `engine` belongs in the identity rule or in calibration variance; current choice (identity) is conservative and may over-segment the registry.
2. Tokenizer-mismatch handling when comparing across engines that expose different token boundary conventions in `top_logprobs`.
3. A minimal L0 distance with published power analysis, so that L0 verdicts carry an explicit confidence rather than a qualitative caveat.
4. Threshold stratification by model size, if calibration shows the same thresholds do not transfer from 3B to 70B models.
