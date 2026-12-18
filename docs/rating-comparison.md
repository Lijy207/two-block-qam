# Seven-model rating comparison and paired confidence intervals

From the repository root, prepare the two provider archives as described in the main README. Run the following command to reproduce the author and comparison-model values in Table 2 and the user-cluster intervals described in the Results.

```console
python -B -X utf8 scripts/compare_ratings.py --output-dir reproduced/comparisons
```

For a single case add `--dataset "MovieLens 100K" --split original`. The other dataset identifier is `FilmTrust`. Other split identifiers are `new`, `confirmation`, `independent` and `fifth`. To choose a different directory containing the locally obtained `ml-100k.zip` and `filmtrust.zip`, pass `--input-dir`.

The routine fits each model using the prescribed training rows and selects hyperparameters on the validation rows for that split. It evaluates seven predictors on the same held-out user/item keys. The six comparators reuse the Q16 arithmetic and estimation code of the public release. The model names used in the output CSV are listed below. All five rank/bias variants use bias penalties in {1, 5, 20} and factor penalties in {2, 10, 40}. The rank-four interaction weight is a numerator divided by 32.

| Method ID | Scoring and model selection |
| --- | --- |
| `proposed` | Full published model using spectral features, ordinal scale and neighbour-residual correction. The final scoring stage is evaluated with the fusion gate tape. |
| `shrink` | Bias plus rank four. Select bias and factor penalties and the interaction numerator (0 through 32) by the joint validation RMSE/MAE rule in `rank_component.choose`. |
| `zero` | Bias-only, selected by the joint rule with interaction numerator fixed at zero. |
| `one` | Bias plus rank four, selected by the joint rule with interaction numerator fixed at 32. |
| `arch_zero` | Bias-only with sequential selection. Minimize bias-only validation RMSE over the bias penalties. |
| `arch_one` | Rank four with sequential selection. Choose the bias penalty as for `arch_zero` and minimize validation RMSE over factor penalties at full interaction weight. |
| `ordinal_spectral` | First-stage spectral estimator. Takes the frozen model's spectral mixture immediately before the ordinal-scale and neighbourhood-residual fusion. |

`ratings_all_methods.csv` contains dataset, split, held-out count, method name, RMSE and MAE, with 70 rows for a full run. RMSE and MAE use the published five-level rating units. FilmTrust ratings follow the same preprocessing as the main experiment. SHA-256 digests of ordered predictions and integer error sums are checked against the archived run for every combination.

`ratings_paired_bootstrap.csv` contains one row per dataset/split. Each difference equals the lowest error among the six comparators minus the proposed method's error on exactly the same ratings. Positive values favour the proposed method. The percentile bounds come from 5,000 paired bootstrap samples that draw whole test users with replacement. The error calculation pools ratings with the sampled user multiplicities, and the winning comparator is chosen again within each draw and each metric. Intervals describe sampling variation among test users conditional on the trained models and split. The reported bounds use 2.5% and 97.5% quantiles with no multiple-comparison adjustment.

The comparison runner contains the selection and bootstrap protocols in portable form. `scripts/rating_comparison_reference.json` stores counts, aggregate error sums, hashes of prediction words and reported interval values for verification. It contains no individual ratings, user or item identifiers, or prediction vectors.

The original partitions also produce `table2.csv` in manuscript column order. A run restricted to a later partition writes only the detailed scores and interval files. The training inputs, selected hyperparameters, numeric Q16 readouts and circuit outputs are checked independently of the final table formatting.
