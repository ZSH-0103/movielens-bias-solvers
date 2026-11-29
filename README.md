# MovieLens bias solvers

Compare five numerical solvers for the **same** ridge-regularized user/movie bias model. The question is how much work it takes to reach a specified stationarity tolerance, not which solver makes the best recommender. This repository contains the reproducibility materials, not the manuscript or the raw MovieLens archives.

## Quick start

Tested with Python 3.13.5 on arm64 macOS. From a clone of this repository:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py --check
python exhibits.py
```

The check compares all five solvers with an independent dense least-squares solution. The last command recreates the vector convergence figure and three LaTeX table bodies in `exhibits/` using the recorded measurements; it does not download data.

## Repeat the measurements

```sh
python experiment.py --download --data ./data
python exhibits.py
```

The first command downloads the official [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) and [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) archives from GroupLens if missing, verifies SHA-256 checksums, runs the disconnected synthetic control, and reruns the MovieLens experiments. If you already have the official ZIP files, use `--data /path/to/archives` without `--download`. Observe the terms in each official archive. Data citation: Harper & Konstan, [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).

Both commands overwrite generated results; keep an unmodified checkout for comparison. No GPU or TeX installation is needed. The requirements pin NumPy, SciPy and Matplotlib. Timings vary by machine and system load.

## Experimental design

- **Solvers:** exact-line-search steepest descent, conjugate gradients, diagonal-preconditioned CG, block Gauss–Seidel (BGS), and BGS with an exact global user/movie offset correction.
- **Paired comparison:** common zero start and relative normal-equation residual of `1e-7`; cap of 500 iterations for MovieLens. Random 80/20 splits use seeds 11, 23 and 37 at ridge penalty 10. Seed 11 also tests penalties 1 and 100. A separate chronological holdout is for predictive assessment only.
- **Sanity check:** The disconnected control is designed so that the global shift is zero at every sweep. The two BGS residual histories must agree; the code checks this and the theoretical convergence factor.

| File | Contents |
| --- | --- |
| `experiment.py` | Data ingestion, sparse operators, solver updates, correctness checks, experiment driver |
| `exhibits.py` | Plot and table generator |
| `results/runs.csv` | 50 solver runs; iterations, success flag, true final residual, runtime, relative objective gap, test RMSE |
| `results/traces.csv` | Per-iteration residual histories, including initialization and capped runs |
| `results/spectra.csv`, `control.csv` | Conditioning and BGS contraction diagnostics; disconnected-graph control |
| `results/prediction.csv`, `environment.json` | Holdout and cold-start results; numerical environment, seeds, thresholds, data checksums |
