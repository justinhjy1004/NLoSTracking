### TODO-List So Far

## Step 1:

✅ Done in `Smoothness/03_adjacency_graphs.ipynb` (graphs saved to `Smoothness/data/`, loader in `util/graphs.py`).

* **Goal:** Make the data long as in 01_smoothness. For each `(AP, metric)` pair, drop `null` RPs, build the 1.2 m Euclidean adjacency graph, and tag pinned nodes (degree $\le 1$ on that subgraph).




Please make the data long as in 01_smoothness. I want to construct an adjacency matrix for each AP, and the connectedness is defined by 1.2m distance. The edges are pinned nodes. I think you need to do per AP because the edges (the ones that do not have measurements in some areas). 

Can you plot them with networkx too for each AP and their graphs. With the layouts in a grid form in an IPYNB?



## Step 2: Independent-Set Masking Generator

✅ Done in `Smoothness/04_interpolation_benchmark.ipynb` §1 (`util/masking.py`; masks saved to `data/masks.csv`). Realized rate plateaus at ~39 % at `p = 1.0`.

* **Goal:** Implement the randomized greedy independent-set sampler: shuffle unpinned nodes with a fixed seed, mask each node with probability $p$ if none of its 1.2 m neighbors are already masked, and repeat for 50 trials across `p = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]`.
* **How to verify:**
* Run automated assertions on every generated mask: **0** pairs of masked nodes share an edge, and **0** pinned nodes are masked.
* Print a table of `input p` vs. `mean realized mask rate` (it should climb smoothly and plateau around 40–50% at `p = 1.0`), plus plot 2–3 sample masks on `AP2` to visually confirm the checkerboard-like spacing.



## Step 3: Exact Interpolators (Unified Interface)

✅ Done in `Smoothness/04_interpolation_benchmark.ipynb` §2 (`util/interpolators.py`: `interpolate(method, G, observed, query)`).

* **Goal:** Implement all four exact methods behind a single function signature (e.g., `interpolate(subgraph, observed_vals, masked_nodes) -> predicted_vals`):
1. **Delaunay Linear** (standard 2D with Euclidean shortcuts).
2. **Pruned Delaunay** (2D linear, dropping any triangle with an edge $> 2.5\text{ m}$).
3. **Graph Harmonic** (1-hop inverse-distance-weighted average of graph neighbors).
4. **Geodesic IDW** (shortest-path graph distance with $q = 2$).


* **How to verify:**
* Run all four methods on a single fixed mask (e.g., `AP2`, `RSSI_mean`, `p = 0.5`, `trial = 0`).
* Assert that every method reproduces observed nodes with `0.0` error (exactness check).
* Print a small side-by-side table of `(x, y, actual, pred_delaunay, pred_pruned, pred_harmonic, pred_geodesic)` for 10 masked RPs, and log how many `NaN`s Pruned Delaunay produces (if any) in 1D corridors.



## Step 4: Combinatorial Benchmark Runner

✅ Done in `Smoothness/04_interpolation_benchmark.ipynb` §3–4 (410,532 rows in ~45 s → `data/benchmark_results.csv.gz`).

* **Goal:** Loop over all `6 APs × 3 metrics × 6 p-values × 50 trials × 4 methods`, running the interpolators and saving every masked RP's `(actual, predicted, abs_error)` alongside its metadata to a flat file (CSV or Parquet).
* **How to verify:**
* Check runtime and row count completeness (no silent crashes on sparse subgraphs like `AP1` or `AP6`).
* Print a sanity-check table showing `NaN %`, `MAE`, and `RMSE` per `(metric, method)` to confirm errors are in realistic physical ranges (e.g., a few dBm for RSSI, a few meters for RTT) before doing deeper analysis.



## Step 5: Predicted vs. Actual Comparison & Diagnostics

✅ Done in `Smoothness/05_interpolation_diagnostics.ipynb` (scatter, MAE vs mask rate, zone/degree breakdown, 01-style floor maps, interactive map, takeaways). Standalone companion: `Smoothness/06_export_interpolation_map.py` → `Smoothness/Interpolation_Visualization.html` (AP × metric × method × p, MAE / bias / prediction / NaN maps, no kernel needed).

* **Goal:** Build the evaluation plots/tables comparing interpolated values against actual measured means—specifically: predicted vs. actual scatter plots, MAE vs. realized mask rate curves per method, and error breakdowns by corridor vs. open room (node degree).
* **How to verify:**
* Inspect the scatter plots for systematic bias or outliers, and check whether the graph-based methods outperform standard Delaunay in the 1D corridors and near the central gap.

## Step 7: Classifier top-N candidates on sparse surveys

✅ Done in `ClassifierCombination/` (self-contained; see its README). Run order: `00_copy_inputs.py` → `01_classifier_topn.ipynb` (run) → `02_classifier_diagnostics.ipynb` (analysis) → `03_export_classifier_map.py`, which rebuilds the interactive companion `ClassifierCombination/Classifier_Visualization.html`.

* **Goal:** Train Demo-style classifiers (proximity clustering, then per-cluster KNN(k=10) / RBF SVM / decision tree with `min_samples_leaf = 10`) on the surveyed RPs only. Survey plans are independent-set masks on the floor graph, `p` = 0.1–1.0, 10 trials; samples 0–49 train, 50–99 test. At a skipped RP, take the top 5 candidates with probability ≥ τ (τ ∈ {0.25, 0.1, none}) and combine their positions (`top1`, `centroid`, `equal_centroid`, `geodesic`).
* **Result:** At τ = 0.25 only 1.0–1.45 candidates are kept, and combining gains at most 0.16 m.
  * **KNN** + `equal_centroid` with no threshold reaches 1.05–1.08 m at skipped RPs (top-1: 1.23–1.39 m), at no cost at surveyed RPs.
  * **SVM** + `geodesic` with no threshold reaches 1.03–1.08 m (1.26 m with RTT alone), but costs 0.17 m at surveyed RPs. τ = 0.1 avoids that cost (1.07–1.13 m).
  * **Decision tree:** too confident to benefit (1.39–1.58 m with RTT-based features).
  * The share within 1 m drops when combining, even though the mean improves.

## Step 8: Signal-space augmentation for the classifiers

✅ Done in `Interpolation/` (self-contained; see its README). Run order: `00_copy_inputs.py` → `01_augmented_classifiers.ipynb` → `02_augmentation_diagnostics.ipynb` → `03_export_augmentation_map.py` (→ `Interpolation/Augmentation_Visualization.html`).

* **Goal:** Give the skipped RPs synthetic fingerprints before training, so the classifier can answer them directly. Compare with Step 7 on the same survey plans.
  * Fills: `none`, `delaunay`, `geodesic_idw`, `harmonic`. Each synthetic sample is the weighted mix of one random real sample per source RP.
  * Modes: `regular` (classes = RPs) and `dense` (+ an edge-midpoint class on each of the 121 graph edges).
  * Models: KNN / SVM / DT. Features: `RTT`, `RTT+RSSI_FTM`. Output: top-1.
* **Result:** Delaunay or harmonic filling cuts the error at skipped RPs from 1.23–1.57 m to **0.71–0.99 m**. This beats Step 7's best combining rule (1.03–1.53 m), at ≤ 0.06 m cost at surveyed RPs.
  * Best: KNN · RTT · regular · delaunay, 0.71 m.
  * Geodesic IDW barely helps, because it averages ~60 RPs.
  * Dense midpoints help DT and the RTT-only models.

## Step 9 (next): Tracking on the graph

* HMM / particle filter on the densified graph, using Gaussian fingerprint likelihoods on the densified map as emissions; walking data for off-grid ground truth; sparser surveys (every 3rd RP); robust (Student-t) likelihood for RSSI_FTM / RTT tails.
