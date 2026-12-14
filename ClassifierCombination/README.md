# ClassifierCombination: classifier top-N candidates on sparse surveys

What happens at a reference point (RP) that was never surveyed? Demo-style classifiers can only answer the RPs they were trained on. This folder tests whether combining the positions of their top candidates still places the user near the skipped RP.

## Setup

* **Floor and data:** the full floor, 6 APs, 86 RPs with 100 samples each (`../NLoS_EETAC.csv`).
* **Survey plans:** independent-set masks on the 1.2 m floor graph (`util/floor.py:sample_mask`).
  * Skip probability `p` ∈ {0.1, 0.2, 0.3, 0.5, 0.7, 1.0}, 10 trials each, plus one full-survey plan (p = 0).
  * Each (p, trial) has its own seeded generator, so the plans are reproducible.
* **Train/test split:** train on samples 0–49 of the surveyed RPs. Test on single samples 50–99 at every RP.
  * At skipped RPs we measure the main question.
  * At surveyed RPs we measure the cost of combining (the control).
* **Feature sets:**
  * `RSSI` (scan)
  * `RTT`
  * `RTT+σ` (RTT standard deviation)
  * `RTT+RSSI_FTM`
  * `all` (RSSI + RTT + RSSI_FTM)

  Missing values are filled with sentinels: −100 dBm for RSSI, 60 m for RTT, 5 m for σ.
* **Models:** proximity clustering (strongest scan RSSI), then one classifier per cluster.
  * `knn`: StandardScaler + KNN, k = 10, distance-weighted.
  * `svm`: StandardScaler + RBF SVC, C = 1, with Platt probabilities.
  * `dt`: decision tree with `min_samples_leaf = 10`. A fully grown tree gives one-hot probabilities, so the leaf limit is what produces probabilities other than 0 and 1.
* **Candidates:** the top 5 RPs with probability ≥ τ, for τ ∈ {0.25, 0.1, none}.
  * The top-1 is always kept.
  * Candidate weights are renormalised.
* **Combiners:**
  * `top1`: the best candidate.
  * `centroid`: probability-weighted mean of the candidates.
  * `equal_centroid`: unweighted mean of the candidates.
  * `geodesic`: the point on the densified floor graph (0.25 m) that minimises Σ w·d_geo².

## Files

| file | what it does |
|---|---|
| `00_copy_inputs.py` | Copies the floor inputs from `../Smoothness/data` (RP table, AP metadata) into `data/`, so this folder stands alone. |
| `01_classifier_topn.ipynb` | Builds the survey plans, checks the combiners, fits every plan × model × feature set and writes the results. |
| `02_classifier_diagnostics.ipynb` | Analysis of the saved results: tables, error vs skip rate, CDFs, zones, floor maps, takeaways. |
| `03_export_classifier_map.py` | Rebuilds `Classifier_Visualization.html`, the interactive map of the results (from the template `util/classifier_map_template.html`). |
| `util/floor.py` | Floor loading, graph, sample loading and masking (copied from `Smoothness/util`). |
| `util/fingerprint.py` | Feature sets, imputation, proximity-clustered classifiers, candidate selection, combiners, floor geometry. |
| `data/classifier_plans.csv` | The survey plans. |
| `data/classifier_rp_summary.csv.gz` | Error per plan × model × features × τ × combiner × RP. |
| `data/classifier_queries.csv.gz` | Query-level errors for a slice of the results, used for the CDFs. |

## Run order

From this folder:

```
../venv/bin/python 00_copy_inputs.py
# execute 01, then 02 (Jupyter)
../venv/bin/python 03_export_classifier_map.py
```

## Results (mean error at skipped RPs, features `all`, all sparse plans)

| model | top1 | τ = 0.25 (best) | τ = 0.1 (best) | no threshold (best) | cost at surveyed RPs, no threshold |
|---|---|---|---|---|---|
| KNN | 1.29 m | 1.20 m | 1.11 m | 1.07 m (`equal_centroid`) | none (0.04 → 0.06 m) |
| SVM | 1.43 m | 1.36 m | 1.08 m | 1.04 m (`geodesic`) | 0.05 → 0.17 m |
| DT | 1.58 m | 1.57 m | 1.55 m | 1.54 m | none |

See the takeaways at the end of `02_classifier_diagnostics.ipynb`.
