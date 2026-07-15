# Calibration

Decision thresholds are derived from measured data, never hardcoded. A
thresholds artifact without its backing dataset is nonconforming (spec
section 7.3).

This directory will contain, for each probe set version:

- the calibration campaign scripts (same model and precision, repeated runs,
  across engines and engine versions, to measure the legitimate noise floor;
  adjacent quantization pairs of the same model, to measure the nearest
  distinct distance);
- the resulting raw dataset;
- the derived `thresholds-<probe_set_version>.json` artifact;
- the separation curves per quantization pair.

`thresholds-0.1.0.example.json` contains development placeholder values so
that the CLI is exercisable end to end. Verdicts produced with it are
nonconforming and the CLI prints a warning when it is used.
