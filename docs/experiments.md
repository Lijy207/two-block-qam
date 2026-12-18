# Reproducing the figures and tables

All commands below run from the repository root after installation. Run `tools/prepare_data.py` first for the entries marked **Data**. See [data.md](data.md). The root command `python -B -X utf8 verify.py --full` runs all of them. Use Python without `-O`.

## Table 1 and Supplementary Methods 5–6

```console
python -B -X utf8 01_multitask_and_objective_reuse/run.py --csv reproduced/table1.csv
```

The input domain has four ordered three-bit observations, four task codes and four query addresses. The two blocks have nine candidates each. The script compares seven starts and two sweeps with exhaustive minimization over 81 ordered parameter pairs. It recompiles the explicit training circuit from `multitask.py` and `training_support.json`, checks the operation sequence against the archived OpenQASM and evaluates all 65,536 combinations with an occupied output register. Each decoded prediction is obtained from the output XOR. Inverse replay must restore every wire.

`panel_inputs.json.gz` contains the ordered panels described in Supplementary Methods 5. The main table uses the expanded panel of 32 cases per task. The original and independent checks use 4 and 32 per task. Scoring follows the paper's task order of Lasso MSE, linear SVM accuracy, two-center adjusted Rand index and rank-one reconstruction MSE. Stored model indices and metrics serve only as checks.

`table1_controls.py` implements classical alternation, exhaustive search and the study's finite-domain adaptations of qBang, 2-QNSCD, ICD and Prog-QAOA. Ten repetitions per stochastic method and case use deterministic seeds. The protocol averages within cases and then across cases. These are comparisons of solution quality. They do not establish speedup at matched resources. To see the separate panel means, run `python -B -X utf8 01_multitask_and_objective_reuse/table1_controls.py --csv reproduced/table1_controls.csv`.

## Figure 2a–f and Supplementary Methods 1–4

```console
python -B -X utf8 01_multitask_and_objective_reuse/fig2.py
```

- Panels a–c compare eight shared losses with independent branches for three shapes and one or four sweeps. The compiler uses the frozen settings in `scale_config.json`. It builds both routes, counts gates, width and depth, and checks paired predictions on 64 matrices per shape and sweep count across every objective. The shared gate lists are also compared with the archived sequences.
- Panels d–f recompile the two eight- and nine-loss catalogs and measure the corresponding fixed-slot circuits. Each fixed-slot increment is 36 native gates. The complete fixed-slot gate count is higher in all four configurations. The script includes 100,000 admissible inputs for each extension comparison, checking all 16 addresses including unused-address fallback. The ninth loss changes 1,568 and 1,448 predictions relative to the default at one and four sweeps.

## Figure 3a–c and the Q16 readout boundary checks · Data

```console
python -B -X utf8 02_coherent_prediction_and_ratings/verify_final.py
```

Both archived gate sequences are replayed forward and backward on 1,032 matrices with eight loss addresses. The script compares all six output bits, checks the phase sign and counts native gates, depth and qubits. It evaluates the two displayed address pairs using the two-branch overlap rules, including objective dephasing and omitted inversion. At zero visibility the phase error is undefined. The separate 900-case test uses ties-to-even rounding and clipping in Supplementary Eq. (75).

## Figure 4a–f and Supplementary Methods 4 and 6 · Data

```console
python -B -X utf8 03_label_access_and_precision/verify.py --all --derive
```

Panels a–c use 32 synthetic matrices and 1,000 local MovieLens patches. Compare the fixed-point loss and penalty updates against high-precision and exact rational references. The penalty scan uses 16 objectives and 0 through 16 fractional bits. The first complete agreement in this scan is at nine fractional bits. The held-out penalty check in Supplementary Methods 6 compares predictive error with model recovery on the two cohorts separately.

Panel d compares local Boolean synthesis against two- and four-round arithmetic at six fractional bits. Panel e enables or disables gate cancellation for the same training rule. Panel f decomposes the 83,439-gate nine-bit penalty circuit. The optional flag `--export reproduced/qasm` exports the 46 corresponding circuit tapes. The same command also runs the ring checks below.

## Table 2 and the public rating results · Data

```console
python -B -X utf8 scripts/compare_ratings.py --output-dir reproduced
```

This command trains the seven predictors, compares the Q16 gate output against the numerical readout on 69,664 retained test pairs and recomputes the paired user-level confidence intervals. It reports the two original partitions in Table 2 and includes the four additional partitions per dataset described in the text. See [rating-comparison.md](rating-comparison.md). The measured prediction gains concern the fitted model. Only the fusion readout is tested as a circuit on the full datasets.

## Reversible training on small graphs, Supplementary Methods 5

```console
python -B -X utf8 04_small_graph_training/run.py --full
```

The compiler uses one ordinal threshold at a time, conditional ridge systems and Q16 rounding after each update. It checks every round against rational arithmetic with the same rounding rule. It covers 500 cases at each of two and twelve rounds for 2 × 2 and 88 cases at twelve rounds for 6 × 6. Componentwise rounding implements the specified update and offers no general guarantee of joint optimality on the Q16 grid.

## Supplementary Figure 3a–e and Supplementary Methods 7

```console
python -B -X utf8 03_label_access_and_precision/verify.py --part ring --all
```

The classical decision trees compare fixed access with adaptive selection on rings of 6, 8 and 10 nodes under four priors. Fixed access uses descending weight and increasing index for ties. The adaptive policy minimizing mean reads and the policy maximizing completion at each budget are solved separately. Costs count online reads. Offline policy construction and quantum speedup are outside this comparison.

Figures 1 and 5 and Supplementary Figures 1 and 2 are schematics. Their operations are covered in the circuit modules above. No additional experiment is assigned to these illustrations.
