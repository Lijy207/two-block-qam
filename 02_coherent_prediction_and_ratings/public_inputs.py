"""Prepare one frozen author-side split from the original public archive, offline."""
import argparse
import zipfile
from pathlib import Path
import numpy as np
from integer_inputs import integer_array

DATASETS = ("MovieLens 100K", "FilmTrust")
SPLITS = ("original", "new", "confirmation", "independent", "fifth")


def read_public(dataset, archive):
    with zipfile.ZipFile(archive) as z:
        if dataset == DATASETS[0]:
            rows = []
            for part in ("base", "test"):
                with z.open("ml-100k/u4." + part) as src:
                    values = integer_array(np.loadtxt(src, usecols=(0, 1, 2), ndmin=2), "MovieLens rows")
                if np.any(values[:, :2] < 1) or np.any(values[:, :2] > np.iinfo(np.int32).max):
                    raise ValueError("Invalid MovieLens user or item identifier.")
                if np.any((values[:, 2] < 1) | (values[:, 2] > 5)):
                    raise ValueError("MovieLens ratings must be integers from 1 to 5.")
                rows.append(values.astype(np.int32))
            return rows
        if dataset != DATASETS[1]:
            raise ValueError(dataset)
        with z.open("ratings.txt") as src:
            data = np.loadtxt(src)
    if len(data) != 35497 or not np.all(np.isfinite(data[:, 2])) or np.any((data[:, 2] < .5) | (data[:, 2] > 4)):
        raise ValueError("Unexpected FilmTrust archive schema.")
    raw_keys = integer_array(data[:, :2], "FilmTrust user and item identifiers")
    if np.any(raw_keys < 1) or np.any(raw_keys > np.iinfo(np.int32).max):
        raise ValueError("Invalid FilmTrust user or item identifier.")
    keys, inv = np.unique(raw_keys, axis=0, return_inverse=True)
    means = np.bincount(inv, weights=data[:, 2]) / np.bincount(inv)
    rows = np.column_stack((keys, np.digitize(means, [1.2, 1.9, 2.6, 3.3]) + 1)).astype(np.int32)
    order = np.random.default_rng(20261129).permutation(len(rows))
    k = len(rows) // 5
    return rows[order[k:]], rows[order[:k]]


def remap(train, validation, test):
    mapped = []
    maps = []
    ids = []
    for i in (0, 1):
        values, counts = np.unique(train[:, i], return_counts=True)
        values = values[np.lexsort((values, -counts))]
        mapping = np.full(max(int(a[:, i].max()) for a in (train, validation, test))+1, -1)
        mapping[values] = np.arange(len(values))
        maps.append(mapping)
        ids.append(values)
    for ratings in (train, validation, test):
        users = maps[0][ratings[:, 0]]
        items = maps[1][ratings[:, 1]]
        ok = (users >= 0) & (items >= 0)
        mapped.append(np.column_stack((users[ok], items[ok], ratings[ok, 2])))
    return (*mapped, *ids)


def prepare(dataset, split, archive):
    raw, official = read_public(dataset, archive)
    j, s = DATASETS.index(dataset), SPLITS.index(split)
    n = len(raw)
    k = n // 10
    ids = np.arange(n)
    first = np.random.default_rng(2026121101+j).permutation(n)
    second = np.random.default_rng(78140931+j).permutation(n)
    fit2, val2, test2 = np.split(second, [8*n//10, 9*n//10])
    if s == 0:
        blocks = (raw[first[k:]], raw[first[:k]], official)
    elif s == 1:
        blocks = (raw[fit2], raw[val2], raw[test2])
    else:
        avoid = np.unique(np.r_[first[:k], val2, test2])
        seeds = (248091, 250317, 263011)
        for seed in seeds[:s-1]:
            sorted_pool = np.setdiff1d(ids, avoid)
            draw = np.random.default_rng(seed+j).permutation(sorted_pool)
            test, valid = draw[:k], draw[k:2*k]
            avoid = np.union1d(avoid, draw[:2*k])
        train = np.setdiff1d(ids, np.r_[test, valid])
        blocks = raw[train], raw[valid], raw[test]
    train, valid, test, users, items = remap(*blocks)
    return dict(train=train, validation=valid, test=test, user_ids=users, item_ids=items,
                n_users=len(users), n_items=len(items), seed=2026131103 + 100000*j)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("archive", type=Path)
    parser.add_argument("inputs", type=Path, help="output .npz holding fit, validation and test inputs")
    parser.add_argument("keys", type=Path, help="output .npy with the held-out user/item keys only")
    args = parser.parse_args()
    arrays = prepare(args.dataset, args.split, args.archive)
    np.savez_compressed(args.inputs, **arrays)
    np.save(args.keys, arrays["test"][:, :2], allow_pickle=False)
