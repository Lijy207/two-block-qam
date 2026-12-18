"""Reproduce the seven rating predictors and the user-cluster bootstrap (Table 2 and the accompanying results)."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "02_coherent_prediction_and_ratings"
sys.path.insert(0, str(MODULE))

import ratings
import rank_component as rank
from public_inputs import DATASETS, SPLITS, prepare
from verify_final import digest

METHODS = ("proposed", "shrink", "zero", "one", "arch_zero", "arch_one", "ordinal_spectral")
SPLIT_IDS = SPLITS


def reference_predictions(training, validation, test_keys, n_users, n_items, seed):
    """Fit the five bias/rank comparators and select their hyperparameters on validation."""
    menu = []
    lookup = {}
    test_parts = {}
    target = validation[:, 2]
    for bias_reg in (1, 5, 20):
        bias, _ = rank.ibias(training, n_users, n_items, bias_reg, rank.Q, False)
        for factor_reg in (2, 10, 40):
            factors = rank.fit_factor(training, bias, n_users, n_items, factor_reg, seed)
            parts = rank.components(validation, bias, factors)
            test_parts[bias_reg, factor_reg] = rank.components(test_keys, bias, factors)
            for weight in range(33):
                errors = rank.metrics(rank.output(parts, weight), target)
                row = dict(l=bias_reg, k=factor_reg, weight=weight, **errors)
                menu.append(row)
                lookup[bias_reg, factor_reg, weight] = row

    bias_reg = min((1, 5, 20), key=lambda reg: lookup[reg, 2, 0]["RMSE"])
    factor_reg = min((2, 10, 40), key=lambda reg: lookup[bias_reg, reg, 32]["RMSE"])
    chosen = {
        "shrink": rank.choose(menu, range(33)),
        "zero": rank.choose(menu, [0]),
        "one": rank.choose(menu, [32]),
        "arch_zero": lookup[bias_reg, factor_reg, 0],
        "arch_one": lookup[bias_reg, factor_reg, 32],
    }
    return {key: rank.output(test_parts[row["l"], row["k"]], row["weight"]) for key, row in chosen.items()}


def paired_intervals(test, predictions, seed):
    """Resample users with replacement; reselect the best comparator for each metric."""
    _, group = np.unique(test[:, 0], return_inverse=True)
    counts = np.bincount(group)
    n_users = len(counts)
    sums = []
    # Comparator minima are taken across the first six columns of each metric.
    for name in (*METHODS[1:], METHODS[0]):
        residual = predictions[name] / rank.Q - test[:, 2]
        sums.extend((np.bincount(group, weights=residual**2),
                     np.bincount(group, weights=np.abs(residual))))
    errors = np.column_stack(sums)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(100):
        multiplicity = rng.multinomial(n_users, np.full(n_users, 1 / n_users), size=50)
        rates = (multiplicity @ errors) / (multiplicity @ counts)[:, None]
        rmse = np.sqrt(rates[:, ::2])
        mae = rates[:, 1::2]
        draws.append(np.column_stack((rmse[:, :-1].min(1) - rmse[:, -1],
                                      mae[:, :-1].min(1) - mae[:, -1])))
    return np.quantile(np.vstack(draws), [.025, .975], axis=0).T


def run_split(dataset, split, archive, expected, frozen):
    dataset_idx, split_idx = DATASETS.index(dataset), SPLITS.index(split)
    label = SPLIT_IDS[split_idx]
    x = prepare(dataset, split, archive)
    train, valid, test = x["train"], x["validation"], x["test"]
    for key, field in (("train", "training_input_sha256"), ("validation", "validation_input_sha256"),
                       ("test", "target_sha256")):
        assert digest(x[key]) == frozen[field], (dataset, label, key)
        assert len(x[key]) == frozen["n_" + key]
    for field in ("n_users", "n_items", "seed"):
        assert x[field] == frozen[field]
    args = train, valid, x["n_users"], x["n_items"], x["seed"]
    model = ratings.fit(*args)
    for stage in ("rank_config", "spectral_config", "scale_config"):
        assert model[stage].tolist() == frozen[stage], (dataset, label, stage)
    keys = test[:, :2]
    pred = reference_predictions(train, valid, keys, *args[2:])
    pred["ordinal_spectral"] = ratings.fusion_inputs(model, keys)[:, 0]
    pred["proposed"] = ratings.predict(model, keys, gates=True)
    numeric = ratings.predict(model, keys)
    np.testing.assert_array_equal(pred["proposed"], numeric)
    assert digest(numeric) == frozen["q16_output_sha256"]
    metrics = {}
    for name in METHODS:
        words = np.ascontiguousarray(pred[name], dtype="<i8")
        metrics[name] = rank.metrics(words, test[:, 2])
        gold = expected["methods"][name]
        if (hashlib.sha256(words.tobytes()).hexdigest() != gold["sha256"] or
                metrics[name]["a"] != gold["abs_sum"] or metrics[name]["s"] != gold["square_sum"]):
            raise ValueError(f"Prediction mismatch: {dataset}, {label}, {name}")
    differences = [min(metrics[n][m] for n in METHODS[1:]) - metrics["proposed"][m]
                   for m in ("RMSE", "MAE")]
    seed = 734191 + dataset_idx * len(SPLITS) + split_idx
    intervals = paired_intervals(test, pred, seed)
    fields = [dataset, label, len(test)]
    summary = [*fields, differences[0], *intervals[0], differences[1], *intervals[1]]
    if len(test) != expected["n"] or [f"{v:.6f}" for v in summary[3:]] != expected["paired_intervals"]:
        raise ValueError(f"Paired interval mismatch: {dataset}, {label}")
    rows = [[*fields, n, metrics[n]["RMSE"], metrics[n]["MAE"]] for n in METHODS]
    return rows, summary


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for row in rows:
            writer.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in row])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, default=MODULE / "inputs")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--split", choices=SPLIT_IDS)
    args = parser.parse_args()
    reference = json.loads(Path(__file__).with_name("rating_comparison_reference.json").read_text(encoding="utf-8"))
    paper = json.loads((MODULE / "rating_reproduction_reference.json").read_text(encoding="utf8"))
    records = {(r["dataset"], r["split"]): r for r in paper["splits"]}
    all_rows, summaries = [], []
    table = []
    for dataset, filename in zip(DATASETS, ("ml-100k.zip", "filmtrust.zip")):
        if args.dataset and args.dataset != dataset:
            continue
        archive = args.input_dir / filename
        if hashlib.sha256(archive.read_bytes()).hexdigest() != paper["provided_inputs"][filename]:
            raise ValueError(f"Unexpected archive digest for {filename}")
        for split, label in zip(SPLITS, SPLIT_IDS):
            if args.split and args.split != label:
                continue
            rows, summary = run_split(dataset, split, archive, reference[dataset][label],
                                      records[dataset, label])
            if label == "original":
                for index, metric in enumerate(("RMSE", "MAE"), 4):
                    # Format from unrounded scores, with the proposed model last.
                    table.append([dataset, metric] + [f"{r[index]:.4f}" for r in rows[1:] + rows[:1]])
            all_rows.extend(rows)
            summaries.append(summary)
            print(f"{dataset} / {label}: {summary[2]} held-out pairs, seven predictors verified.", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.dataset and not args.split:
        count = sum(r[2] for r in summaries)
        assert count == paper["total_ratings"] == 69664
        print(f"{count} Q16 fusion outputs agree with the numerical readout.")
    if table:
        write_csv(args.output_dir / "table2.csv",
                  ["dataset", "metric", "Shrink. R4", "Bias", "Unshr. R4", "Seq. bias",
                   "Seq. R4", "Ord. spec.", "Ours"], table)
    write_csv(args.output_dir / "ratings_all_methods.csv", ["dataset", "split", "n_test", "method", "rmse", "mae"], all_rows)
    write_csv(args.output_dir / "ratings_paired_bootstrap.csv",
              ["dataset", "split", "n_test", "delta_rmse", "delta_rmse_lo", "delta_rmse_hi",
               "delta_mae", "delta_mae_lo", "delta_mae_hi"], summaries)


if __name__ == "__main__":
    main()
