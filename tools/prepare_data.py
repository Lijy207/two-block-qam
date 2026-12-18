"""Rebuild the local rating inputs from the two original, user-supplied ZIPs.

Run from a public release checkout with Python 3.12 and NumPy 2.3.5.
The SHA-256 checks bind all reconstructed files to the author release.
"""

import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RATINGS = Path("02_coherent_prediction_and_ratings") / "inputs"
PRECISION = Path("03_label_access_and_precision")
HASHES = {
    "ml-100k.zip": "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229",
    "filmtrust.zip": "de4a55cb4ae26f663d88e9ad1ba1fae2d0d6d7a7499e37dc5245bab470c2d13c",
    "phase_inputs.npz": "b9f8b41cd328e04e1b6fe11bf9c402e4e1ae0365c6cd95891155ca5b35cb6deb",
    "inputs1032.json": "eef93b9cf224e3ecc8f3d7f1f215629ce90dc3c9bb9b925caeeca20e8087b444",
    "scoring_inputs.json": "eee9c8833910f09d3804bcd9dcee32130d5e1a1876840d0e179a2db15ccd01ae",
}


def check(name, data):
    actual = hashlib.sha256(data).hexdigest()
    if actual != HASHES[name]:
        raise ValueError(f"{name}: expected SHA-256 {HASHES[name]}, obtained {actual}")


def patches(archive, fold):
    """Select 1,000 held-out edges from one published MovieLens split.

    Choose the user who rated the target and shares the most observed items
    with the test user. Break ties by user ID. The two smallest shared item
    IDs determine the other two columns of the 2 by 3 patch.
    """
    with archive.open(f"ml-100k/{fold}.base") as handle:
        train = np.loadtxt(handle, dtype=np.int32, usecols=(0, 1, 2))
    with archive.open(f"ml-100k/{fold}.test") as handle:
        test = np.loadtxt(handle, dtype=np.int32, usecols=(0, 1, 2))
    ratings = defaultdict(dict)
    viewers = defaultdict(list)
    for user, item, score in train.tolist():
        ratings[user][item] = score
        viewers[item].append(user)
    item_sets = {user: set(items) for user, items in ratings.items()}
    rows = []
    for index in np.random.default_rng(73619).permutation(len(test)):
        user, item, truth = map(int, test[index])
        best_user = None
        best_shared = set()
        for other in viewers[item]:
            shared = item_sets.get(user, set()) & item_sets[other]
            if len(shared) < 2:
                continue
            if (len(shared) > len(best_shared)
                    or (len(shared) == len(best_shared) and other < best_user)):
                best_user, best_shared = other, shared
        if best_user is None:
            continue
        first, second = sorted(best_shared)[:2]
        rows.append([ratings[user][first], ratings[user][second],
                     ratings[best_user][first], ratings[best_user][second],
                     ratings[best_user][item], truth])
        if len(rows) == 1000:
            return rows
    raise ValueError(f"{fold}: the archive did not yield 1,000 valid patches")


def synthetic_main():
    rng = random.Random(2026112903)
    records = []
    seen = set()
    while len(records) < 32:
        u = [rng.choice((-1, 0, 1)) for _ in range(2)]
        v = [rng.choice((-2, -1, 0, 1, 2)) for _ in range(3)]
        matrix = tuple(3 + a*b for a in u for b in v)
        if not any(u) or not any(v) or matrix in seen:
            continue
        seen.add(matrix)
        records.append([*matrix[:2], *matrix[3:], matrix[2]])
    return records


def json_bytes(value, pretty=False):
    # The reference JSON files were emitted with Windows line endings.
    style = {"indent": 2} if pretty else {"separators": (",", ":")}
    return (json.dumps(value, **style) + "\n").replace("\n", "\r\n").encode("utf-8")


def phase_bytes(rows):
    """Preserve the reference ZIP metadata on Windows, Linux and macOS."""
    arrays = {
        "rating.npy": np.asarray([[*row[:2], 3, *row[2:]] for row in rows], dtype=np.uint8),
        "mask.npy": np.full(len(rows), 59, dtype=np.uint8),
    }
    stream = BytesIO()
    with ZipFile(stream, "w") as out:
        for name, values in arrays.items():
            member = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            member.create_system = 0  # reference ZIP's host-system marker
            member.compress_type = ZIP_DEFLATED
            with out.open(member, "w", force_zip64=True) as handle:
                np.lib.format.write_array(handle, values, allow_pickle=False)
    return stream.getvalue()


def rebuild(movie_bytes, film_bytes):
    check("ml-100k.zip", movie_bytes)
    check("filmtrust.zip", film_bytes)
    with ZipFile(BytesIO(movie_bytes)) as archive:
        main = synthetic_main() + patches(archive, "u1")
    known = [row[:5] for row in main]
    scores = {
        "heldout": [row[-1] for row in main],
        "synthetic": [i < 32 for i in range(len(main))],
    }
    files = {
        RATINGS / "ml-100k.zip": movie_bytes,
        RATINGS / "filmtrust.zip": film_bytes,
        RATINGS / "phase_inputs.npz": phase_bytes(known),
        PRECISION / "inputs1032.json": json_bytes(known, pretty=True),
        PRECISION / "scoring_inputs.json": json_bytes(scores),
    }
    for path, content in files.items():
        check(path.name, content)
    return files


def prepare(root, movie, film):
    root = root.resolve()
    if not (root / RATINGS.parent).is_dir() or not (root / PRECISION).is_dir():
        raise ValueError(f"{root} must be the extracted public repository root")
    files = rebuild(movie.read_bytes(), film.read_bytes())
    for relative in files:
        path = root / relative
        if path.exists():
            check(relative.name, path.read_bytes())
    for relative, data in files.items():
        path = root / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temp = Path(handle.name)
                handle.write(data)
            try:
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        print(f"Verified {relative.as_posix()}  {HASHES[path.name]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movielens", type=Path, required=True, help="original GroupLens ml-100k.zip")
    parser.add_argument("--filmtrust", type=Path, required=True, help="original FilmTrust filmtrust.zip")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root (defaults to this script's repository)")
    args = parser.parse_args()
    try:
        prepare(args.root, args.movielens, args.filmtrust)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Data preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
