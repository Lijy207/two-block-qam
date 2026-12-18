# Programmable Two-Block Quantum Alternating Minimization

Software v1.1.0 for *Programmable quantum alternating minimization circuits for multiple learning objectives* (PQAM20261216).

Jiaye Li, Hang Xu, Jinjing Shi and Shichao Zhang · [MIT](LICENSE) · [Software citation](CITATION.cff)

This CPU implementation reproduces the numerical experiments in the article and its Supplementary Information. It includes the comparators used in the paper. Circuit checks use ideal logical gates, bit-packed basis-state replay and analytical two-branch interference. The public rating models are trained classically. The reversible circuit evaluates the final fusion, and separate small rating graphs exercise reversible training.

## Install and run

Use a 64-bit installation of Python 3.12. Run the commands from the extracted directory containing `verify.py`. A virtual environment is recommended.

```console
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Then run

```console
python -m pip install -r requirements.txt
python -B -X utf8 verify.py --smoke
```

The smoke test requires no downloads after installation. It checks the finite-domain circuit on 65,536 training/task/query combinations, verifies workspace restoration and checks numerical edge cases. The last line should read `PASS`. To reproduce all seven columns of Table 1 without rating data, run

```console
python -B -X utf8 01_multitask_and_objective_reuse/run.py --csv reproduced/table1.csv
```

## Full reproduction

Obtain the two original ZIPs following [Data sources and preparation](docs/data.md). Replace the two paths below. Data preparation is offline and verifies the fingerprints of the original files.

```console
python -B -X utf8 tools/prepare_data.py --movielens "/path/to/ml-100k.zip" --filmtrust "/path/to/filmtrust.zip"
python -B -X utf8 verify.py --full --output-dir reproduced
```

Use a fresh output directory for each run. Leave Python assertions enabled. The full command uses a single BLAS thread per process. The tested environment is CPython 3.12.14 and NumPy 2.3.5 on 64-bit Windows. Floating-point libraries on other platforms may affect exact prediction digests. An assertion failure or any nonzero exit requires investigation.

| Output in `reproduced/` | Paper result |
| --- | --- |
| `table1.csv` and `table1.log` | Four tasks, six comparators and the proposed circuit. The log also covers Supplementary Methods 5–6. |
| `figure2.log` | Sharing, independent branches, fixed slots and whole-catalog recompilation |
| `figure3-and-fusion.log` | Interference, cleanup, resource counts and 900 fusion boundary checks |
| `figure4-and-supplementary-figure3.log` | Precision, circuit costs and ring label access |
| `table2.csv` | Both original dataset splits in the manuscript column order |
| `ratings_all_methods.csv` and `ratings_paired_bootstrap.csv` | Ten partitions, seven models and paired user-level intervals |
| `small-graph-training.log` | Reversible two-block training on 2 × 2 and 6 × 6 graphs |
| `run.json` | Successful run manifest with software versions and stage times |

The [experiment guide](docs/experiments.md) maps the numerical panels and supporting checks to individual commands. See the [rating comparison protocol](docs/rating-comparison.md) for metric definitions. Figure artwork is outside the scope of this numerical release.

## Integrity and reuse

`python -B -X utf8 verify.py --integrity-only` checks the files listed in [checksums.json](checksums.json). The [provenance record](docs/provenance.json) identifies the source manuscript and implementation. The author code and gate lists use the MIT license. The two rating collections have separate terms and are obtained from their providers. Keep local data and generated inputs out of any public archive.
