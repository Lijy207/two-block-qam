"""Recompute the six controls in Table 1 and Supplementary Methods 5-6.

These finite-domain adaptations simulate the sampling distributions used
in this study. They do not reproduce the optimizers' original benchmarks.
Only training scores enter selection. All methods are evaluated on the
same held-out cases as the separately verified reversible circuit in run.py.
"""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

import multitask

HERE = Path(__file__).resolve().parent
TASKS = ("lasso_regression", "linear_svm", "two_means", "rank_one")
METRICS = ("MSE", "Accuracy", "ARI", "MSE")
PANELS = {"original": 4, "expanded": 32, "independent": 32}
REPEATS = 10
BUDGET = 2400
FINAL_SHOTS = 64


def seed(label):
    """Stable, UTF-8 encoded stream names used in the experiment."""
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little")


def measured(theta, shots, rng):
    """Sample one Ry layer followed by a forward nearest-neighbour CNOT chain."""
    probs = np.sin(theta * 0.5) ** 2
    raw = rng.random((*theta.shape[:-1], shots, theta.shape[-1])) < probs[..., None, :]
    bits = np.bitwise_xor.accumulate(raw.astype(np.uint8), axis=-1)
    return np.sum(bits * (1 << np.arange(theta.shape[-1])), axis=-1)


def qbang(initial, energy, rng):
    """Parameter-shift gradients with momentum and a rank-one inverse metric update."""
    theta = initial.copy()
    k, n = theta.shape
    shots = 16
    shifts = np.concatenate((np.zeros((1, n)), np.eye(n), -np.eye(n))) * (np.pi / 2)
    inv = np.tile(np.eye(n), (k, 1, 1))
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    best = np.full(k, np.inf)
    selected = theta.copy()
    for step in range(1, BUDGET // (shots * (2 * n + 1)) + 1):
        outcomes = measured(theta[:, None, :] + shifts, shots, rng)
        values = energy[outcomes].mean(axis=-1)
        take = values[:, 0] < best
        selected[take] = theta[take]
        best = np.minimum(best, values[:, 0])
        grad = (values[:, 1:n+1] - values[:, n+1:]) / 2
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        moment = m / (1 - 0.9 ** step) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        theta -= 0.01 * np.einsum("rij,rj->ri", inv, moment) / step ** 0.2
        eps = 0.2 / step
        prod = np.einsum("rij,rj->ri", inv, grad)
        den = 1 - eps + eps * (grad * prod).sum(axis=-1)
        inv = (inv - eps * prod[:, :, None] * prod[:, None, :] / den[:, None, None]) / (1 - eps)
    return measured(selected, FINAL_SHOTS, rng)


def qnscd(initial, energy, rng):
    """Two random coordinates with a sampled, regularized metric block."""
    theta = initial.copy()
    k, n = theta.shape
    rows = np.arange(k)
    block = np.empty((k, 2, 2))
    for _ in range(BUDGET // 6):
        axes = rng.random((k, n)).argsort(axis=1)[:, :2]
        # Four preparations produce six independent fair Pauli-Y signs here.
        u, v, w = rng.choice([-1, 1], size=(3, k, 2))
        block[:, 0, 0] = (1 - u[:, 0] * u[:, 1]) / (4 * (n - 1)) + (1 - 2 / n)
        block[:, 1, 1] = (1 - v[:, 0] * v[:, 1]) / (4 * (n - 1)) + (1 - 2 / n)
        block[:, 0, 1] = block[:, 1, 0] = (
            (u * w).sum(axis=1) / 8 - u.sum(axis=1) * v.sum(axis=1) / 16
        )
        signs = rng.choice([-1, 1], size=(k, 2))
        shifted = np.repeat(theta[:, None, :], 2, axis=1)
        shifted[rows[:, None], np.arange(2), axes] += signs * np.pi / 2
        gradient = signs * energy[measured(shifted, 1, rng)[..., 0]]
        update = np.linalg.solve(block, gradient[..., None])[..., 0] / (n - 1)
        theta[rows[:, None], axes] -= 0.5 * update
    return measured(theta, FINAL_SHOTS, rng)


def icd(initial, energy, rng):
    """Fit a sinusoid at three angles and update one random coordinate."""
    theta = initial.copy()
    k, n = theta.shape
    rows = np.arange(k)
    shots = 16
    angles = np.array([0, 2 * np.pi / 3, 4 * np.pi / 3])
    for _ in range(BUDGET // (3 * shots)):
        axis = rng.integers(n, size=k)
        selected = np.repeat(theta[:, None, :], 3, axis=1)
        selected[rows[:, None], np.arange(3)[None, :], axis[:, None]] = angles
        values = energy[measured(selected, shots, rng)].mean(axis=-1)
        cc = 2 / 3 * (values * np.cos(angles)).sum(axis=1)
        ss = 2 / 3 * (values * np.sin(angles)).sum(axis=1)
        valid = np.hypot(cc, ss) > 1e-12
        theta[rows[valid], axis[valid]] = (np.arctan2(ss[valid], cc[valid]) + np.pi) % (2 * np.pi)
    return measured(theta, FINAL_SHOTS, rng)


def prog_qaoa(initial, energy, rng):
    """Depth-one diagonal cost phase and X mixers with finite-shot angle selection."""
    k, n = initial.shape
    best = np.full(k, np.inf)
    selected = np.zeros((k, len(energy)))
    angles = list(itertools.product((0.5, 1., 2., 4., 8., 16.), (0.12, 0.35, 0.65, 1.0)))
    shots = BUDGET // len(angles)
    for gamma, beta in angles:
        psi = np.exp(-1j * gamma * energy) / np.sqrt(len(energy))
        c, s = np.cos(beta), -1j * np.sin(beta)
        for axis in range(n):
            a = psi.reshape(-1, 2, 1 << axis)
            lo, hi = a[:, 0, :].copy(), a[:, 1, :].copy()
            a[:, 0, :] = c * lo + s * hi
            a[:, 1, :] = s * lo + c * hi
        prob = np.abs(psi) ** 2
        assert abs(1 - prob.sum()) < 1e-11
        prob /= prob.sum()
        estimate = energy[rng.choice(len(energy), size=(k, shots), p=prob)].mean(axis=1)
        selected[estimate < best] = prob
        best = np.minimum(best, estimate)
    return np.stack([rng.choice(len(energy), size=FINAL_SHOTS, p=p) for p in selected])


STOCHASTIC = {"qBang": qbang, "2-QNSCD": qnscd, "ICD": icd, "Prog-QAOA": prog_qaoa}


def select_models(costs, tag):
    """Train ten paired repetitions in parallel on the 81 legal model indices."""
    n = (len(costs) - 1).bit_length()
    penalty = 1 << int(costs.max()).bit_length()
    raw = np.full(1 << n, penalty, dtype=np.int64)
    raw[:len(costs)] = costs
    initial = np.stack([
        np.random.default_rng(seed(tag + "init" + str(j))).uniform(0, 2 * np.pi, n)
        for j in range(REPEATS)
    ])
    for name, solve in STOCHASTIC.items():
        samples = solve(initial, raw / penalty, np.random.default_rng(seed(tag + name)))
        # Use the lowest training cost among legal final samples. The specified
        # fallback for an entirely illegal batch is the first legal model.
        yield name, [
            int(min((z for z in row if z < len(costs)), key=lambda z: (costs[z], z), default=0))
            for row in samples
        ]


def classical_alternation(costs):
    """Seven initializations and two sweeps with deterministic ties."""
    grid = costs.tolist()
    models = []
    for start in range(2, 9):
        b = start
        for _ in range(2):
            a = min(range(9), key=lambda i: grid[i][b])
            b = min(range(9), key=grid[a].__getitem__)
        models.append((grid[a][b], a, b))
    _, a, b = min(models)
    return 9 * a + b


def score(case, model):
    task = case["task"]
    a, b = divmod(model, 9)
    pred = np.array([multitask.decoder(task, q, a, b) for q in case["probes"]])
    truth = np.asarray(case["truth"])
    if task == 1:
        return float(np.mean(pred == truth))
    if task == 2:
        return multitask.ari(truth.tolist(), pred.tolist())
    return float(np.mean((pred / 2 - truth) ** 2))


def evaluate(cases):
    results = {}
    for case in cases:
        panel, task = case["panel"], case["task"]
        # Preserve the original case labels used to seed each random stream.
        case_id = ("repeat22-" if panel == "independent" else "") + str(case["case"])
        tag = TASKS[task] + "-" + case_id
        grid = multitask.raw_energy(task, case["train"])
        models = dict(select_models(grid.ravel(), tag))
        alt = classical_alternation(grid)
        direct = int(grid.argmin())
        assert alt == direct == case["model_index"], tag
        models.update({"Alt.": [alt], "Direct": [direct]})
        for name, choices in models.items():
            value = float(np.mean([score(case, model) for model in choices]))
            results.setdefault((panel, task, name), []).append(value)

    rows = []
    for panel, size in PANELS.items():
        for task, label in enumerate(TASKS):
            for name in (*STOCHASTIC, "Alt.", "Direct"):
                values = results[panel, task, name]
                assert len(values) == size
                rows.append(dict(panel=panel, task=label, metric=METRICS[task], method=name,
                                 instances=size, runs_per_instance=REPEATS if name in STOCHASTIC else 1,
                                 mean=float(np.mean(values))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Optional output file for the six controls on all panels.")
    args = parser.parse_args()
    with gzip.open(HERE / "panel_inputs.json.gz", "rt", encoding="utf-8") as handle:
        cases = json.load(handle)
    rows = evaluate(cases)
    with (HERE / "table1_controls_reference.json").open(encoding="utf-8") as handle:
        expected = json.load(handle)
    for row in rows:
        target = expected[row["panel"]][row["task"]][row["method"]]
        if abs(row["mean"] - target) > 1e-12:
            raise ValueError(f"Mean differs from the archived value {target}: {row}")
    for panel in PANELS:
        print(f"{panel} panel" + (" (Table 1)" if panel == "expanded" else ""))
        print("task,metric," + ",".join((*STOCHASTIC, "Alt.", "Direct")))
        for task, label in enumerate(TASKS):
            values = [r["mean"] for r in rows if r["panel"] == panel and r["task"] == label]
            print(f"{label},{METRICS[task]}," + ",".join(f"{v:.9f}" for v in values))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
