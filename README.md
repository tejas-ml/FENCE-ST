# FENCE-ST

FENCE-ST is a training-free denoiser for spatial transcriptomics. For each tissue section it learns a low-rank basis of gene programs from a held-out split of the molecules, smooths each program over the spatial graph with total-variation (fused) penalties chosen on complementary molecule splits, and then uses a separate held-out split to choose between the unsmoothed profile, a one-spacing Gaussian smoother and a mixture of the program model with that smoother. It needs no pretrained weights and no section labels. `docs/ARCHITECTURE.md` gives the equations.

The reported configuration is `configs/a0.25.json`. It fixes the mixture weight at alpha = 0.25; all other settings are the defaults of the code as delivered.

## AI authorship

FENCE-ST was designed and implemented by an AI system (ChatGPT), which delivered it as its third design iteration (internally `fence_st_v3_gpt`) together with the unit tests. The work followed a nine-stage, human-gated protocol for human-assisted AI research, described in the accompanying main manuscript. The researchers added one option, `program_alphas`, which restricts the list of mixture weights that the output gate may try; the default list reproduces the delivered behaviour exactly. The frozen configuration uses `program_alphas: [0.25]`. The researchers ran every experiment and checked every number.

## Repository layout

```
fence_st_v3/          model package (config, data loading, spatial graph, core algorithm, CLI, evaluation)
model.py              drop-in adapter: train(adata, psdata, ...)
run.py                command-line entry point (train, benchmark)
configs/
  a0.25.json          frozen reported configuration (program_alphas = [0.25])
  default.json        configuration as delivered by ChatGPT
  reference_free.json delivered configuration without the reference directions
  ablations/          development ablation configurations (151673 only)
tests/                the 13 unit tests delivered with the model
scripts/
  run_all.sh          benchmark over the 12 DLPFC sections and CID44971, seeds 3156, 0, 1
  validate_synthetic.py  synthetic checks described in docs/VALIDATION.md
docs/                 architecture notes and validation record of the delivered code
examples/             synthetic validation outputs of the delivered code
data/                 score tables reported in the FENCE-ST manuscript
```

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/tejas-ml/FENCE-ST.git
cd FENCE-ST
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch            # or the CUDA build matching your driver
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

The fixed benchmark scoring additionally needs Scanpy and R with the `mclust` package (`Rscript` on PATH). `requirements-benchmark-py310.txt` lists a pinned Python 3.10 profile for that step.

## Tests

```bash
python -m pytest -q
```

All 13 tests pass.

## Running the model

The model reads raw integer counts from `adata.raw.X` (or `adata.layers['counts']`) and 2D coordinates from `adata.obsm['spatial']`. `psdata` is an optional log1p-normalized reference (pseudo-spot) expression matrix with the same genes; pass `None` to fit without it. Labels are never read.

```python
import os
os.environ["FENCE_V3_CONFIG"] = "configs/a0.25.json"
from model import train

adata = train(adata, psdata, key_added="denoised", device="cpu", random_seed=3156)
# adata.layers["denoised"]: denoised linear expression, same spot and gene order
```

From the command line, on a SPIDER-format data bundle (a pickle holding `realST` and `pseudoST`):

```bash
python run.py train --input path/to/DLPFC_151673.pickle --config configs/a0.25.json \
  --out runs/151673 --device cpu --seed 3156 --save-h5ad
```

Only load pickle files from a trusted source.

## Reproducing the benchmark

The processed data bundles are the ones released with SPIDER (https://github.com/compbiolabucf/SPIDER). Place them so that `<root>/data/processed/dlpfc12/DLPFC_<section>.pickle` and `<root>/data/processed/CID44971_experiment.pickle` exist, then run:

```bash
export FENCE_V3_CONFIG=configs/a0.25.json
bash scripts/run_all.sh <root> runs/a0.25 cpu
```

Scoring is normalize_total(1e4), log1p, PCA with 20 components, mclust EEI with K = 7, then ARI, NMI and related scores. The mean over the 12 DLPFC sections averages the three seeds within each section and then averages sections equally. Ablations use the files in `configs/ablations/` in place of `a0.25.json`.

## Score tables

`data/` holds the tables reported in the FENCE-ST manuscript: per-section scores of FENCE-ST and the seven comparison methods (Raw, SPIDER, STAGATE, DUSTED, SEDR, stGRL and DenoiseST), summary tables, paired Wilcoxon tests, per-domain Jaccard scores, boundary metrics, the per-run FENCE-ST scores over three seeds, and the comparison of FENCE-ST variants. No raw data are included.

The scripts that produced the figures and the baseline runs are not included here, because they depend on the internal benchmark layout and on saved baseline outputs.

## License

MIT. See `LICENSE`.
