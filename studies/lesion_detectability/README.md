# Lesion detectability study

Data and code for *A task-based framework for evaluating low-contrast lesion detectability in simulated wide-cone helical head CT*. The [main README](../../README.md) gives the result in short.

**Question.** When FS-Hybrid detects a faint lesion better than WFBP, does it show the lesion more clearly, or does it only keep the background steadier across positions and angles?

## Check the results on a CPU

Run these from the repository root after the [installation](../../README.md#quick-start).

```bash
bash scripts/reproduce_study.sh values      # 159 reported values against the result files
bash scripts/reproduce_study.sh statistics  # every statistic recomputed from the scores
bash scripts/reproduce_study.sh scan        # one scan, from phantom to background error
```

- `statistics` repeats the bootstrap from the 36,864 score records and compares the 22 tables and JSON files with the released ones by SHA-256.
- `scan` simulates one noiseless 70 keV scan at 0°, reconstructs it four ways and compares 16 background errors (4 sites × 4 methods) with the GPU values. The tolerance is 0.02 HU.
- Exact hashes were confirmed with Python 3.12 and NumPy 2.4. Another NumPy or SciPy version may change the last digits. In that case compare the values, not the hashes.

## Design

| Dataset | Head | Geometry | Sites | Lesions |
|:--|:--|:--|:--|:--|
| `eval_p0` (primary) | Closed-Dome | 320 rows, 9.17° half-cone | S0 to S5 | 6 mm, +10 HU at every site, 14 mm, +20 HU at S0 |
| `eval_forbild` | FORBILD | 320 rows, 9.17° | F0, F1 | 6 mm, +10 HU |
| `eval_64row` | Closed-Dome | 64 rows, or 320 rows at 5× distance, both 1.85° | S0, S2 | 6 mm, +10 HU |
| `eval_factorial` | Closed-Dome | 320 rows, 9.17° | S0, S2 | The other 5 combinations of 6 or 14 mm and +10 or +20 HU |

Every dataset uses eight starting angles and 32 independent noise draws per class. `manifest_frozen.json` fixes the design, and `seed_registry.json` lists the noise seeds. Both were set before the evaluation runs.

| Name in the files | Meaning |
|:--|:--|
| `helical_wfbp` | WFBP |
| `helical_wfbp_ssp_matched` | WFBP smoothed along z to the slice thickness of Exact 1-PI |
| `exact_1pi_apodized` | Exact 1-PI (Katsevich) with a Gaussian window |
| `fs_hybrid` | Low frequencies from Exact 1-PI, high frequencies from WFBP |
| `score_npw` | Nonprewhitening observer with a fixed brain reference (primary) |
| `score_cs` | Center-surround observer, which estimates the background next to the lesion |
| `score_npwe` | Nonprewhitening observer with an eye filter |
| `pooled` / `within` | All sites and angles together / each site and angle on its own, then averaged |

## Result files

| File in `results/` | Content |
|:--|:--|
| `scores/scores_eval_*.csv` | One row per image and method with all three observer scores |
| `auc_details.csv`, `auc_summary.csv`, `auc_per_stratum.csv` | AUC values, differences and intervals |
| `pooled_dprime.csv`, `posthoc_dprime_within.csv` | Detectability *d*′, pooled and within strata |
| `posthoc_h0_counterfactual.csv` | AUC after exchanging only the background offset |
| `posthoc_matched_cone.csv` | Wide and narrow cone at the same two sites |
| `factorial_summary.csv`, `posthoc_factorial_joint.csv` | Effects of lesion size and contrast |
| `mechanism_*.csv` | Background error, lesion signal, noise power and variance components |
| `checks/` | Precision, slab, GPU parity, WFBP parameter and FreeCT comparison values |
| `pilot/` | Pilot scores used to choose the sample size, not used in the final results |

## Results that limit the main claim

These values are for the 6 mm, +10 HU lesion, FS-Hybrid minus WFBP.

- **Same site and angle.** The mean AUC changed by −0.0008 (95% CI −0.0016 to −0.0002) and *d*′ fell from 5.90 to 4.69.
- **Local background.** The center-surround AUC changed by +0.0002 in Closed-Dome (CI includes 0) and by −0.027 in FORBILD.
- **Eye filter.** The NPWE AUC changed by −0.003 in both heads. The CI includes 0 in FORBILD. Against WFBP with matched slice thickness the change was −0.012 in Closed-Dome.
- **Noise.** FS-Hybrid had 1.87 times the low-frequency noise power of WFBP, with nearly the same pixel noise.
- **Narrow cone.** The pooled NPW gain was +0.002 with 64 rows and +0.004 at 5× distance, against +0.267 at the same two sites with the wide cone.
- **WFBP settings.** WFBP error depends on row weighting and pitch. `checks/wfbp_sensitivity.csv` lists the values. The study setting is not the best case for WFBP.

The intervals describe noise only. Sites, angles and anatomy are fixed, and no correction for multiple comparisons was made.

## Run the full simulation

This step needs CUDA GPUs and `diffct` 2.5.4 or later. The study used NVIDIA A100 and H100 cards with TF32 turned off, and produced 5,888 noisy scans and 23,552 reconstructions.

```bash
python -m pip install -e ".[dev,iterative]"
cd studies/lesion_detectability/src
python -m forward_recon.pipeline verify-slab --cache-root /path/to/cache --phi 0
python -m forward_recon.queue_runner plan --manifest ../manifest_frozen.json --cache-root /path/to/cache --stage eval_p0
python -m forward_recon.queue_runner sbatch --manifest ../manifest_frozen.json --cache-root /path/to/cache --stage eval_p0 --out-dir jobs/
python -m observer_stats.reproduce --cache-root /path/to/cache --out /path/to/results
```

The `sbatch` step only writes Slurm files. Set `PRISM_CLUSTER_PYTHON`, `PRISM_SHORT_PARTITIONS` and `PRISM_LONG_PARTITIONS` for your cluster first.

## Not included

- **Reconstructed image regions.** The cache is too large for Git. The `mechanism_*` tables were computed from it, so a CPU can check them against the reported values but cannot recompute them.
- **The original scripts of the WFBP parameter sweep and the adapted FreeCT code.** Only the resulting values are given. FreeCT_wFBP is a separate GPL project.
- **Unedited manifests.** Storage paths, job numbers and internal names were removed. Each released manifest states the SHA-256 of its original. The design is unchanged.

In the code, `v1.2` means the [earlier geometry benchmark](../../docs/geometry-benchmark.md).

The runs used an earlier commit of `katnet-ct`. The pinned commit differs only by one deleted experimental layer that this study does not use.
