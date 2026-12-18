"""Fit, freeze and use the author-side final public-rating model.

The archived MovieLens and FilmTrust protocol uses integer scores on 1..5,
zero-based row/column indices, and at least 40 users and items.
"""
import argparse
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import rank_component as rank
import scale_component as scale
import spectral_component as spectral
from integer_inputs import integer_array

Q = rank.Q


def select_joint(candidates):
    minimum = rank.error_scales([row[1:] for row in candidates])

    def key(row):
        scores = row[1:] / minimum
        return max(scores), sum(scores), row[0]

    return min(candidates, key=key)[0]


def validation_score(config, prediction, target):
    result = rank.metrics(prediction, target)
    return config, result["RMSE"], result["MAE"]


def fit(train, validation, n_users, n_items, seed):
    train = integer_array(train, "Training rows")
    validation = integer_array(validation, "Validation rows")
    if min(n_users, n_items) < 40:
        raise ValueError("The published neighborhood protocol requires at least 40 users and 40 items.")
    for rows in (train, validation):
        if rows.ndim != 2 or rows.shape[1] != 3:
            raise ValueError("Expected user, item, rating columns.")
        if not len(rows):
            raise ValueError("Training and validation data must be nonempty.")
        if (rows[:, 0].min() < 0 or rows[:, 0].max() >= n_users or rows[:, 1].min() < 0
                or rows[:, 1].max() >= n_items or rows[:, 2].min() < 1 or rows[:, 2].max() > 5):
            raise ValueError("Indices or rating outside the published domain.")

    target = validation[:, 2]
    candidates = []
    biases = {}
    factors = {}
    for bias_reg in (1, 5, 20):
        bias, _ = rank.ibias(train, n_users, n_items, bias_reg, Q, False)
        biases[bias_reg] = bias
        for factor_reg in (2, 10, 40):
            pair = rank.fit_factor(train, bias, n_users, n_items, factor_reg, seed)
            factors[bias_reg, factor_reg] = pair
            parts = rank.components(validation, bias, pair)
            for weight in range(33):
                metrics = rank.metrics(rank.output(parts, weight), target)
                candidates.append(dict(l=bias_reg, k=factor_reg, weight=weight, **metrics))
    chosen = rank.choose(candidates, range(33))
    bias = biases[chosen["l"]]
    factors = factors[chosen["l"], chosen["k"]]
    model = dict(zip(("mean", "user_bias", "item_bias", "user_factor", "item_factor"), (*bias, *factors)))
    model["rank_config"] = np.asarray([chosen["l"], chosen["k"], chosen["weight"]])
    reference = rank.output(rank.components(validation, bias, factors), chosen["weight"])

    (ux, ix), user_degree, item_degree = spectral.spectral(train, n_users, n_items)
    degrees = user_degree[validation[:, 0]] * item_degree[validation[:, 1]]
    model.update(degree_cut=int(np.median(degrees)), user_degree=user_degree, item_degree=item_degree)
    high = degrees > model["degree_cut"]
    fits = {}
    candidates = []
    for dim in (4, 12):
        user_features, item_features = ux[:, :dim+1], ix[:, :dim+1]
        for reg in (5, 25, 80):
            params = spectral.train(train, user_features, item_features, n_users, n_items, reg)
            fits[dim, reg] = params
            ordinal = spectral.ordinal(validation, user_features, item_features, params)
            for med in (0, 1):
                for low in range(5):
                    for upper in range(5):
                        cfg = (dim, reg, med, low, upper)
                        pred = spectral.readout(reference, ordinal, high, med, low, upper)
                        candidates.append(validation_score(cfg, pred, target))
    cfg = select_joint(candidates)
    dim, reg = cfg[:2]
    spec_args = (ux[:, :dim+1], ix[:, :dim+1], fits[dim, reg])
    names = ("spectral_mean", "spectral_a", "spectral_b")
    model.update(dict(zip(names, fits[dim, reg])))
    model.update(spectral_config=np.asarray(cfg), user_features=spec_args[0], item_features=spec_args[1])
    first = spectral.readout(reference, spectral.ordinal(validation, *spec_args), high, *cfg[2:])

    neighborhood = scale.neighbors(train, n_users, n_items, bias)
    delta = scale.contribution(validation, neighborhood)
    model.update(neighborhood)
    fits = {}
    candidates = []
    for reg in (2, 10, 40):
        fits[reg] = scale.two_block(train, n_users, n_items, reg)
        ordinal = scale.ordinal(validation, fits[reg])
        for low in range(5):
            for upper in range(5):
                for knn in range(5):
                    cfg = (reg, low, upper, knn)
                    score = scale.combine(first, ordinal, delta, high, low, upper, knn)
                    candidates.append(validation_score(cfg, score, target))
    cfg = select_joint(candidates)
    model.update(dict(zip(("scale_mean", "scale_a", "scale_p", "scale_b", "scale_q"), fits[cfg[0]])))
    model["scale_config"] = np.asarray(cfg)
    return model


def fusion_inputs(model, keys):
    """Return the two Q16 predictions, residual correction and two weights."""
    keys = integer_array(keys, "User and item indices")
    if keys.ndim != 2 or keys.shape[1] != 2:
        raise ValueError("Pass exactly the user and item indices.")
    users, items = keys.T
    if (len(keys) and (users.min() < 0 or users.max() >= len(model["user_degree"])
                      or items.min() < 0 or items.max() >= len(model["item_degree"]))):
        raise ValueError("Unknown user/item index.")
    def take(names):
        return tuple(model[name] for name in names.split())

    bias = take("mean user_bias item_bias")
    pair = take("user_factor item_factor")
    base = rank.output(rank.components(keys, bias, pair), model["rank_config"][2])
    high = model["user_degree"][users] * model["item_degree"][items] > model["degree_cut"]
    spec = spectral.ordinal(keys, model["user_features"], model["item_features"],
                            take("spectral_mean spectral_a spectral_b"))
    first = spectral.readout(base, spec, high, *model["spectral_config"][2:])
    second = scale.ordinal(keys, take("scale_mean scale_a scale_p scale_b scale_q"))
    delta = scale.contribution(keys, model)
    _, low, upper, knn = model["scale_config"]
    return np.column_stack((first, second, delta, np.where(high, upper, low), np.full(len(keys), knn)))


def predict(model, keys, gates=False):
    """Return an integer in [Q, 5*Q] for every pair; dividing by Q gives stars."""
    arguments = fusion_inputs(model, keys)
    if gates:
        from gate_replay import fusion_scores
        return fusion_scores(arguments)
    first, second, delta, weight, knn = arguments.T
    return np.clip(first + rank.rounding(weight * (second-first) + knn * delta, 4), Q, 5*Q)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit")
    train.add_argument("inputs", type=Path, help="NPZ with train, validation, n_users, n_items, seed")
    train.add_argument("model", type=Path, help="output .npz")
    score = sub.add_parser("predict")
    score.add_argument("model", type=Path)
    score.add_argument("keys", type=Path, help="N by 2 array (.npy)")
    score.add_argument("output", type=Path, help="integer Q16 predictions (.npy)")
    score.add_argument("--gates", action="store_true", help="execute the published fusion tape")
    args = parser.parse_args()
    if args.command == "fit":
        with np.load(args.inputs, allow_pickle=False) as inputs:
            model = fit(inputs["train"], inputs["validation"], int(inputs["n_users"]),
                        int(inputs["n_items"]), int(inputs["seed"]))
        np.savez_compressed(args.model, **model)
    else:
        keys = np.load(args.keys, allow_pickle=False)
        with np.load(args.model, allow_pickle=False) as stored:
            model = dict(stored.items())
        np.save(args.output, predict(model, keys, args.gates), allow_pickle=False)


if __name__ == "__main__":
    main()
