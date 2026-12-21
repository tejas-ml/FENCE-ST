# Validation performed for this release

No DLPFC or CID data were available in the execution environment. **No real-benchmark ARI, SPIDER win, or GPU timing is claimed.**

## Correctness

13 pytest tests passed. Coverage includes:

- Exact count conservation and repeatable four-way thinning.
- TV solution versus an independently optimized scalar convex objective.
- Zero-penalty identity and preservation of constant programs.
- Coordinate-local graph bounds and Gaussian pooling normalization.
- Identical end-to-end output after changing realST tissue labels, .uns radius and normalized .X.
- Raw gene-name alignment and rejection of noninteger counts.
- Reference gene ordering and annotation exclusion.
- Drop-in adapter return contract, audit serialization and H5AD round trip.
- Basis dependence restricted to A, constant-mode selection and restoration of global torch settings.
- Invalid configs/duplicate-coordinate rejection.
- Fixed scoring constants, preprocessing code and historical homogeneity argument order.

Python 3.10 syntax parsing and shell syntax checks passed. Execution used Python 3.12 and torch 2.5.1+cpu, not the suggested Python 3.10/torch 2.1.2 GPU environment. `examples/environment.json` records local versions. No Scanpy/R/mclust execution occurred here; the scoring implementation is preserved from the preceding repo and protocol assertions check its constants, not an end-to-end R run.

## Synthetic behavior checks

Generator: `scripts/validate_synthetic.py`. Fixed synthetic seed 123 and model seed3156. Small runs use rank24, no reference directions, 100 TV iterations and two repeats. Values below are log-expression MSE against known simulated mean expression, **not ARI**.

| Synthetic setting | Shape | Raw MSE | One-spacing Gaussian MSE | V3 MSE |
|---|---:|---:|---:|---:|
| Sharp layers | 256 x 160 | 2.22374 | 0.33042 | 0.33667 |
| Smooth gradient | 256 x 160 | 2.09364 | 0.35843 | 0.32170 |
| Spatially unstructured types | 256 x 160 | 2.20535 | 0.57023 | 0.59923 |

V3 slightly worsened this MSE in two of these three settings. This directly illustrates that the held-out selector is not an oracle for full-depth error. No settings were changed to remove these negative results. Small run times were approximately 0.6–1.0 seconds after imports. These examples cover only a few artificial distributions and do not estimate generalization to tissue.

## Benchmark-size execution

A **4096-spot x 3000-gene** synthetic layer example completed with the default configuration (rank64, two repeats, 160 TV iterations, no supplied reference) on CPU in **20.13 seconds** measured inside fit_counts, excluding data generation/imports. Output was finite, nonnegative and correctly shaped; maximum row-total deviation from 10,000 was 0.001953125 from float32 rounding.

On this synthetic example, raw/Gaussian/v3 log MSE was 0.27038 / 0.03458 / 0.02259. This favorable result does not cancel the small examples' failures and is not a biological performance result. Timing is hardware/workload dependent; a reference basis increases runtime. GPU throughput and determinism remain untested.

Full audit records, all candidate choices and configurations are in `examples/synthetic_validation.json` and `examples/size_check.json`.

## Before claiming a result

Freeze the code/config after development on 151673. Run all 12 sections and the three fixed seeds with the unchanged scorer. Compare section-wise seed means and the equal-section DLPFC mean against the supplied historical 0.5082 target, and report all section and donor results. CID is a separate domain and a separate score. Treat 151673 as the development section, not independent validation. Repeatedly adapting to other section labels invalidates them as untouched test data.
