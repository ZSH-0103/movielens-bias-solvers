"""Compare sparse solvers for ridge-regularized two-way rating effects."""

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve
from zipfile import ZipFile

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh, svds


ROOT = Path(__file__).resolve().parent
DATASETS = {
    "100K": ("ml-100k", "u.data", "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"),
    "1M": ("ml-1m", "ratings.dat", "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"),
}
METHODS = ("SD", "BGS", "Balanced BGS", "CG", "PCG")
SEEDS = (11, 23, 37)
TOL = 1e-7
CAP = 500


def load_data(folder, dataset, download):
    name, member, digest = DATASETS[dataset]
    path = folder / f"{name}.zip"
    if not path.exists() and download:
        folder.mkdir(parents=True, exist_ok=True)
        urlretrieve(f"https://files.grouplens.org/datasets/movielens/{name}.zip", path)
    if not path.exists():
        raise SystemExit(f"Missing {path}; pass --download or provide the official ZIP.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected archive checksum: {path}")
    with ZipFile(path) as archive:
        raw = archive.read(f"{name}/{member}").replace(b"::", b" ")
    rows = np.fromstring(raw.decode("ascii"), sep=" ", dtype=np.int64).reshape(-1, 4)
    users = np.unique(rows[:, 0], return_inverse=True)[1]
    movies = np.unique(rows[:, 1], return_inverse=True)[1]
    return users, movies, rows[:, 2].astype(float), rows[:, 3]


@dataclass
class Graph:
    counts: object
    transpose: object
    user_degree: np.ndarray
    movie_degree: np.ndarray
    rhs: np.ndarray
    mean: float

    @classmethod
    def from_training(cls, users, movies, ratings, shape):
        counts = coo_matrix((np.ones(len(ratings)), (users, movies)), shape=shape).tocsr()
        user_degree = np.bincount(users, minlength=shape[0])
        movie_degree = np.bincount(movies, minlength=shape[1])
        mean = float(np.mean(ratings))
        centered = ratings - mean
        rhs = np.r_[np.bincount(users, centered, minlength=shape[0]),
                    np.bincount(movies, centered, minlength=shape[1])]
        return cls(counts, counts.T.tocsr(), user_degree, movie_degree, rhs, mean)


class System:
    def __init__(self, graph, ridge):
        if ridge <= 0:
            raise ValueError("A positive ridge penalty is required.")
        self.graph = graph
        self.ridge = ridge
        self.split = len(graph.user_degree)
        self.user_diag = graph.user_degree + ridge
        self.movie_diag = graph.movie_degree + ridge
        self.diag = np.r_[self.user_diag, self.movie_diag]
        self.rhs = graph.rhs

    def multiply(self, vector):
        users, movies = vector[:self.split], vector[self.split:]
        return np.r_[self.user_diag * users + self.graph.counts @ movies,
                     self.movie_diag * movies + self.graph.transpose @ users]

    def balanced_shift(self, users, movies):
        return (movies.sum() - users.sum()) / self.rhs.size


def solve(system, method, tol=TOL, cap=CAP):
    """Return coefficients and relative normal-equation residual history from zero."""
    if method not in METHODS:
        raise ValueError(method)
    coeff = np.zeros_like(system.rhs)
    residual = system.rhs.copy()
    scale = np.linalg.norm(residual)
    if scale == 0:
        return coeff, [0.0]
    history = [1.0]
    split = system.split
    users, movies = coeff[:split], coeff[split:]
    if method in ("CG", "PCG"):
        precond = residual / system.diag if method == "PCG" else residual.copy()
        direction = precond.copy()
        product = residual @ precond
    if method in ("BGS", "Balanced BGS"):
        movie_effect = np.zeros(split)
    for _ in range(cap):
        if method == "SD":
            action = system.multiply(residual)
            step = (residual @ residual) / (residual @ action)
            coeff += step * residual
            residual -= step * action
        elif method in ("CG", "PCG"):
            action = system.multiply(direction)
            step = product / (direction @ action)
            coeff += step * direction
            residual -= step * action
            precond = residual / system.diag if method == "PCG" else residual.copy()
            new_product = residual @ precond
            direction = precond + (new_product / product) * direction
            product = new_product
        else:
            users[:] = (system.rhs[:split] - movie_effect) / system.user_diag
            movies[:] = (system.rhs[split:] - system.graph.transpose @ users) / system.movie_diag
            next_effect = system.graph.counts @ movies
            residual[:split] = movie_effect - next_effect
            residual[split:] = 0.0
            movie_effect = next_effect
            if method == "Balanced BGS":
                shift = system.balanced_shift(users, movies)
                users += shift
                movies -= shift
                movie_effect -= shift * system.graph.user_degree
                residual[:split] -= shift * system.ridge
                residual[split:] += shift * system.ridge
        history.append(float(np.linalg.norm(residual) / scale))
        if history[-1] <= tol:
            history[-1] = float(np.linalg.norm(system.rhs - system.multiply(coeff)) / scale)
            if history[-1] <= tol:
                break
    history[-1] = float(np.linalg.norm(system.rhs - system.multiply(coeff)) / scale)
    return coeff, history


def self_check():
    users = np.array([0, 0, 0, 1, 1, 2, 2]); movies = np.array([1, 1, 2, 1, 3, 0, 3])
    ratings = np.array([1., 4., 2., 5., 3., 1., 5.])
    graph = Graph.from_training(users, movies, ratings, (4, 5))
    design = np.zeros((len(ratings), 9))
    design[np.arange(len(ratings)), users] = 1
    design[np.arange(len(ratings)), 4 + movies] = 1
    for ridge in (0.1, 10.):
        system = System(graph, ridge)
        explicit = design.T @ design + ridge * np.eye(9)
        target = np.linalg.lstsq(np.vstack((design, np.sqrt(ridge) * np.eye(9))),
                                 np.r_[ratings - ratings.mean(), np.zeros(9)], rcond=None)[0]
        probe = np.arange(9, dtype=float)
        np.testing.assert_allclose(system.multiply(probe), explicit @ probe)
        offset = np.r_[np.ones(4), -np.ones(5)]
        shifted = probe + system.balanced_shift(probe[:4], probe[4:]) * offset
        np.testing.assert_allclose(design @ probe, design @ shifted)
        np.testing.assert_allclose(shifted @ offset, 0., atol=1e-13)
        for method in METHODS:
            coeff, history = solve(system, method, tol=1e-11, cap=3000)
            assert history[-1] <= 1e-11, method
            np.testing.assert_allclose(coeff, target, atol=1e-9)
    flat = Graph.from_training(users, movies, np.ones_like(ratings), (4, 5))
    assert all(solve(System(flat, 10), method)[1] == [0.] for method in METHODS)


def split_data(data, order):
    users, movies, ratings, _ = data
    cut = 4 * len(ratings) // 5
    train, test = order[:cut], order[cut:]
    graph = Graph.from_training(users[train], movies[train], ratings[train],
                                (int(users.max()) + 1, int(movies.max()) + 1))
    return graph, (users[test], movies[test], ratings[test])


def predict(system, coeff, test):
    users, movies, _ = test
    return system.graph.mean + coeff[users] + coeff[system.split + movies]


def rmse(errors):
    return float(np.sqrt(np.mean(errors ** 2)))


def spectrum(system):
    size = system.rhs.size
    operator = LinearOperator((size, size), matvec=system.multiply, dtype=float)
    largest = eigsh(operator, k=1, which="LA", v0=np.ones(size), return_eigenvectors=False)[0]
    cross = system.graph.counts.multiply((1 / np.sqrt(system.user_diag))[:, None])
    cross = cross.multiply((1 / np.sqrt(system.movie_diag))[None, :]).tocsr()
    sigma = float(svds(cross, k=1, which="LM", v0=np.ones(min(cross.shape)), return_singular_vectors=False)[0])
    return dict(raw=float(largest / system.ridge), scaled=(1 + sigma) / (1 - sigma),
                bgs_factor=sigma ** 2)


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def disconnected_control(results):
    degree = 100
    left, right = np.indices((degree, degree)).reshape(2, -1)
    users = np.r_[left, left + degree]
    movies = np.r_[right, right + degree]
    ratings = np.repeat([4., 2.], degree ** 2)
    graph = Graph.from_training(users, movies, ratings, (2 * degree, 2 * degree))
    system = System(graph, 1.)
    rows = []
    histories = {}
    for method in METHODS:
        _, history = solve(system, method, cap=1500)
        histories[method] = history
        rows.append(dict(method=method, iterations=len(history) - 1, final=history[-1]))
    np.testing.assert_allclose(histories["BGS"], histories["Balanced BGS"], atol=1e-13)
    np.testing.assert_allclose(histories["BGS"][2] / histories["BGS"][1], (degree / (degree + 1)) ** 2)
    save_csv(results / "control.csv", rows)


def run(folder, download):
    results = ROOT / "results"; results.mkdir(exist_ok=True)
    disconnected_control(results)
    runs, traces, diagnostics, predictions = [], [], [], []
    for dataset in DATASETS:
        data = load_data(folder, dataset, download)
        for seed in (*SEEDS, "time"):
            order = (np.argsort(data[3], kind="stable") if seed == "time"
                     else np.random.default_rng(seed).permutation(len(data[2])))
            graph, test = split_data(data, order)
            for ridge in ((1., 10., 100.) if seed == SEEDS[0] else (10.,)):
                system = System(graph, ridge)
                reference, ref_history = solve(system, "PCG", tol=1e-13, cap=CAP)
                assert ref_history[-1] <= 1e-13
                ref_pred = predict(system, reference, test)
                if ridge == 10.:
                    cold = (graph.user_degree[test[0]] == 0) | (graph.movie_degree[test[1]] == 0)
                    predictions.append(dict(dataset=dataset, split=seed, train=len(order)-len(test[2]),
                        test=len(test[2]), users=len(graph.user_degree), movies=len(graph.movie_degree),
                        median_degree=float(np.median(graph.user_degree.tolist() + graph.movie_degree.tolist())),
                        max_degree=int(max(graph.user_degree.max(), graph.movie_degree.max())),
                        mean_rmse=rmse(graph.mean-test[2]), fit_rmse=rmse(ref_pred-test[2]),
                        cold=int(cold.sum()), warm_rmse=rmse((ref_pred-test[2])[~cold]) if not cold.all() else None,
                        cold_rmse=rmse((ref_pred-test[2])[cold]) if cold.any() else None))
                if seed == "time":
                    continue
                if seed == SEEDS[0]:
                    diagnostics.append(dict(dataset=dataset, ridge=ridge, **spectrum(system)))
                for method in np.random.default_rng(seed + int(ridge)).permutation(METHODS):
                    start = perf_counter()
                    coeff, history = solve(system, method)
                    seconds = perf_counter() - start
                    delta = coeff - reference
                    denominator = reference @ system.multiply(reference)
                    gap = float((delta @ system.multiply(delta)) / denominator)
                    runs.append(dict(dataset=dataset, seed=seed, ridge=ridge, method=method,
                        iterations=len(history)-1, residual=history[-1], converged=history[-1] <= TOL,
                        seconds=seconds, relative_gap=gap, test_rmse=rmse(predict(system, coeff, test)-test[2])))
                    traces.extend(dict(dataset=dataset, seed=seed, ridge=ridge, method=method, iteration=index,
                                       residual=value) for index, value in enumerate(history))
                print(f"Finished {dataset}, seed {seed}, lambda {ridge:g}", flush=True)
    for filename, rows in (("runs", runs), ("traces", traces), ("spectra", diagnostics), ("prediction", predictions)):
        save_csv(results / f"{filename}.csv", rows)
    metadata = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
                    tol=TOL, cap=CAP, seeds=SEEDS, checksum={key: value[2] for key, value in DATASETS.items()})
    (results / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--download", action="store_true", help="download missing archives from GroupLens")
    parser.add_argument("--check", action="store_true", help="only run independent small-system checks")
    args = parser.parse_args()
    self_check()
    print("Dense least-squares, shift-invariance and zero-gradient checks passed.", flush=True)
    if not args.check:
        run(args.data, args.download)
