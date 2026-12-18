"""Reproduce the quantitative results of the article and Supplementary Information."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
TRAIN = "01_multitask_and_objective_reuse"
RATING = "02_coherent_prediction_and_ratings"
PRECISION = "03_label_access_and_precision"
SMALL = "04_small_graph_training"


def integrity():
    manifest = json.loads((ROOT / "checksums.json").read_text(encoding="utf-8"))
    for relative, expected in manifest.items():
        path = ROOT / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Integrity check failed: {relative}")
    print(f"Verified {len(manifest)} release files.", flush=True)


def check_inputs():
    from tools.prepare_data import HASHES, RATINGS, PRECISION as precision_dir
    for filename, expected in HASHES.items():
        directory = precision_dir if filename.endswith(".json") else RATINGS
        path = ROOT / directory / filename
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Missing or changed local input: {filename}. "
                             "See docs/data.md and run tools/prepare_data.py before --full.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="exhaustive four-task circuit check and numerical tests (default)")
    mode.add_argument("--full", action="store_true", help="run both tables, all numerical figure panels and supporting checks")
    mode.add_argument("--integrity-only", action="store_true", help="check distributed scientific files only")
    ap.add_argument("--output-dir", type=Path, help="save logs and run manifest (default for --full: reproduced/)")
    args = ap.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        ap.error("Use the standard Python interpreter without optimization so checks execute.")
    integrity()
    if args.integrity_only:
        return
    import numpy
    output = (args.output_dir or Path("reproduced")).resolve() if (args.full or args.output_dir) else None
    if output:
        output.mkdir(parents=True, exist_ok=True)
        # A failed stage must not leave an earlier success manifest in place.
        (output / "run.json").unlink(missing_ok=True)
    if args.full:
        check_inputs()
    commands = [("regressions", ["test_regressions.py"])]
    if args.full:
        commands += [
            ("table1", [f"{TRAIN}/run.py", "--csv", str(output / "table1.csv")]),
            ("figure2", [f"{TRAIN}/fig2.py"]),
            ("figure3-and-fusion", [f"{RATING}/verify_final.py"]),
            ("figure4-and-supplementary-figure3", [f"{PRECISION}/verify.py", "--all", "--derive"]),
            ("table2", ["scripts/compare_ratings.py", "--output-dir", str(output)]),
            ("small-graph-training", [f"{SMALL}/run.py", "--full"]),
        ]
    else:
        commands.append(("table1-circuit", [f"{TRAIN}/run.py"]))
    env = {**os.environ, "PYTHONUTF8":"1", "PYTHONDONTWRITEBYTECODE":"1", "OPENBLAS_NUM_THREADS":"1",
           "MKL_NUM_THREADS":"1", "OMP_NUM_THREADS":"1"}
    env.pop("PYTHONPATH", None)
    stages = []
    with tempfile.TemporaryDirectory(prefix="two-block-qam-") as cwd:
        for name, (entry, *parameters) in commands:
            print(f"Running {name} ...", flush=True)
            start = time.perf_counter()
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT / entry), *parameters],
                                    cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    encoding="utf-8", errors="replace")
            print(result.stdout, end="", flush=True)
            if output:
                (output / (name + ".log")).write_text(result.stdout, encoding="utf-8")
            result.check_returncode()
            stages.append(dict(stage=name, seconds=round(time.perf_counter()-start, 3)))
    if output:
        summary = dict(version="1.1.0", mode="full" if args.full else "smoke", python=platform.python_version(),
                       numpy=numpy.__version__, platform=platform.system(), passed=True, stages=stages)
        (output / "run.json").write_text(json.dumps(summary,indent=2)+"\n", encoding="utf-8")
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
