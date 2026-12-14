# Interpolation: classifiers trained on an interpolated survey

What if the classifier could name a reference point (RP) that was never surveyed? Before training, every skipped RP gets synthetic fingerprints interpolated from its surveyed neighbours. The classifier then answers it directly. In `ClassifierCombination/`, by contrast, the top candidates of a classifier that only knows the surveyed RPs were combined.

## Setup

* **Floor and data:** the full floor, 6 APs, 86 RPs with 100 samples each (`../NLoS_EETAC.csv`).
* **Survey plans:** the same 61 plans as `ClassifierCombination`, with the same sampler and seeds.
  * Independent-set masks with `p` ∈ {0.1, 0.2, 0.3, 0.5, 0.7, 1.0}, 10 trials each, plus the full survey (p = 0).
* **Fills:** each one is a weighted mean of surveyed RPs. It gives weights wᵢ over source RPs (`util/augment.py:interp_weights`).

  | fill | sources | weights |
  |---|---|---|
  | `none` | – | no synthetic samples (= ClassifierCombination top-1) |
  | `delaunay` | the Delaunay triangle of surveyed RPs that contains the RP | barycentric (harmonic outside the hull: 46 of 1203 cases) |
  | `geodesic_idw` | every surveyed RP | d_geo⁻² along the floor graph |
  | `harmonic` | the surveyed graph neighbours | 1/d |

* **Synthetic samples:** 50 per skipped RP. Each is Σ wᵢ · sᵢ, where sᵢ is one random real training sample of source RP i.
  * Per feature, the draws that missed the AP are dropped and the weights renormalised.
  * Mixing independent draws makes the samples tighter than real ones: the std ratio is 0.80 for Delaunay, 0.70 for harmonic and 0.52 for geodesic.
* **Modes:**
  * `regular`: the classes are the RPs.
  * `dense`: one more class at the midpoint of each of the 121 graph edges, 0.6 m from both ends. Its samples are ½ s_u + ½ s_v, built the same way.
* **Models:** Demo pipeline (proximity clustering on scan RSSI, then one classifier per cluster).
  * KNN (k = 10, distance-weighted)
  * RBF SVM
  * decision tree (`min_samples_leaf = 10`)
* **Features:** `RTT` and `RTT+RSSI_FTM`. Missing values are filled with sentinels, as in ClassifierCombination.
* **Train/test:**
  * Training: real samples 0–49 of the surveyed RPs, plus the synthetic samples.
  * Test: real samples 50–99 of every RP.
  * The estimate is the position of the top-1 class.

## Files

| file | what it does |
|---|---|
| `00_copy_inputs.py` | Copies the floor inputs (RP table, AP metadata) from `../Smoothness/data` into `data/`. |
| `01_augmented_classifiers.ipynb` | Builds the plans, checks the synthetic samples, runs every plan × fill × mode × features × model (in parallel, ~11 min on 8 cores) and saves the results. |
| `02_augmentation_diagnostics.ipynb` | Analysis: main tables, cost at surveyed RPs, midpoint answers, comparison with Step 7, error vs skip rate, zones, floor maps, takeaways. |
| `03_export_augmentation_map.py` | Rebuilds `Augmentation_Visualization.html`, the interactive map, from the template `util/augmentation_map_template.html`. |
| `util/augment.py` | Interpolation weights, random-draw synthetic samples, midpoint classes, and `run_plan` (the benchmark unit). |
| `util/floor.py`, `util/fingerprint.py` | Copies of the ClassifierCombination helpers, so this folder stands alone. |
| `data/aug_plans.csv` | The survey plans. |
| `data/aug_rp_summary.csv.gz` | Error per plan × fill × mode × model × features × RP (`masked`, `mean`, `median`, `p90`, `le1`, `le05`, `pred_mid`). |

## Run order

From this folder:

```
../venv/bin/python 00_copy_inputs.py
# execute 01, then 02 (Jupyter)
../venv/bin/python 03_export_augmentation_map.py
```

Notebook 01 checks that `none · regular` reproduces the ClassifierCombination top-1 errors exactly, and that at p = 0 every fill gives the same result.

## Results (mean error at skipped RPs, all sparse plans)

| features | model | top1 | Step 7 best (combining) | augment best | rule | surveyed RPs (augment) |
|---|---|---|---|---|---|---|
| RTT | KNN | 1.23 m | 1.05 m | **0.71 m** | regular · delaunay | 0.02 m |
| RTT | SVM | 1.39 m | 1.12 m | **0.78 m** | dense · delaunay | 0.06 m |
| RTT | DT | 1.43 m | 1.39 m | **0.94 m** | dense · delaunay | 0.06 m |
| RTT+RSSI_FTM | KNN | 1.29 m | 1.07 m | **0.83 m** | regular · harmonic | 0.04 m |
| RTT+RSSI_FTM | SVM | 1.35 m | 1.03 m | **0.94 m** | regular · harmonic | 0.04 m |
| RTT+RSSI_FTM | DT | 1.57 m | 1.53 m | **0.99 m** | dense · delaunay | 0.05 m |

* Delaunay and harmonic perform about the same, and both cut the error by 0.4–0.55 m.
* Geodesic IDW gains only 0.07–0.18 m. It averages ~60 RPs, so its fingerprints regress toward the floor mean.
* Dense mode helps the tree and the RTT-only models.
* The gain is largest in the corridors. The gap edge (y = 7) stays the hardest.

See the takeaways at the end of `02_augmentation_diagnostics.ipynb`.
