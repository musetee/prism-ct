# PRISM-CT

**PRISM-CT is an open-source framework for evaluating how CT acquisition and reconstruction affect low-contrast lesion detectability.** It simulates helical head CT scans with and without a lesion, reconstructs the same projections four ways, and measures how well model observers can tell the two cases apart.

[简体中文](README.zh-CN.md) · [Simulator](#ct-simulator) · [Interactive demo](https://musetee.org/playgrounds/prism-ct/) · [Example study](#example-study) · [Quick start](#quick-start) · [Zenodo v0.2.0](https://doi.org/10.5281/zenodo.25641957)

## Workflow

![A helical scan of a digital head, matched images with and without a lesion, and receiver operating characteristic curves for two reconstruction methods.](docs/assets/workflow.png)

*Two of the four methods are shown. The images are from a noiseless 70 keV scan. The curves use [nonprewhitening (NPW) observer scores](studies/lesion_detectability/results/scores/scores_eval_p0.csv) from noisy 120 kVp scans pooled across six sites and eight starting angles.*

1. **Simulate the scan.** Insert a lesion of known size and contrast into a digital head. Simulate scans with and without it. The model accounts for the X-ray spectrum, quantum noise and beam hardening.
2. **Reconstruct the volume.** Give each method the same projections. Compare weighted filtered backprojection (WFBP), WFBP with matched slice thickness, Katsevich Exact 1-PI and the frequency-split hybrid (FS-Hybrid).
3. **Evaluate detectability.** Three model observers score the same image patch at a known site. They use a fixed reference, a local background estimate or an eye filter. Varying the decision threshold gives a receiver operating characteristic (ROC) curve. Its area (AUC) measures how well scores separate lesion-present from lesion-absent images.

**What changes when the target moves?** Pool all sites and tube starting angles to test performance across conditions. Then compare images at the same site and angle to isolate local discrimination. The difference helps distinguish a steadier background from a more visible lesion.

## CT simulator

**Change the scanner geometry while keeping the head and lesion fixed.** PRISM-CT traces four sub-rays per detector cell through a continuous 3D head model, independently of the reconstruction grid. Both X-ray models use the same water- and bone-equivalent path lengths.

![A helical source and curved detector define the rays. Water and bone path lengths feed a 70 keV reference and a 120 kVp model with optional Poisson noise.](docs/assets/simulator.svg)

*The scanner and Closed-Dome head are schematic. Each spectrum is scaled to its own peak.*

| Input | Settings in the Python code |
|---|---|
| [Scanner](src/research/head_cone_beam.py#L381-L454) | Detector rows, channels, spacing at isocenter, source-to-isocenter distance and source-to-detector distance |
| [Helical scan](studies/lesion_detectability/src/forward_recon/sites.py#L507-L558) | Pitch, views per turn, number of turns and tube starting angle |
| [Target](studies/lesion_detectability/src/forward_recon/sites.py#L51-L94) | Head phantom (Closed-Dome or FORBILD), lesion position, diameter and contrast |
| [X-ray model](studies/lesion_detectability/src/forward_recon/pipeline.py#L338-L355) | Noiseless 70 keV reference or 120 kVp with beam-hardening correction and optional Poisson noise |

**What determines scan coverage?** In the wide-cone preset, 512 channels span a transverse scan field of view of about **279 mm**. The 320 rows cover **192 mm** along the rotation axis at isocenter.

<details>
<summary>How the three study presets change coverage and table travel</summary>

All three use pitch 1.0 and 0.60 mm row spacing at isocenter. The third preset multiplies both source distances in the wide-cone setup by five. It narrows the cone and fan angles while keeping the table travel per turn fixed.

| Preset | Rows | Half-cone angle | Table travel per turn |
|---|---:|---:|---:|
| Narrow cone | 64 | 1.85° | 38.4 mm |
| Wide cone | 320 | 9.17° | 192 mm |
| Fivefold distances | 320 | 1.85° | 192 mm |

For a centered curved detector, the ideal scan diameter is `2R sin(γ)`, where `R` is the source-to-isocenter distance and `γ` is the half-fan angle. With [512 channels at a spacing of 0.55 mm at isocenter](src/scripts/run_head_ct_benchmark.py#L65-L72) and `R = 595 mm`, the half-fan angle is `γ = 512 × 0.55 / (2 × 595) rad`. The reconstructed image can cover a smaller area.

</details>

## Interactive demo

[Explore the scanner](https://musetee.org/playgrounds/prism-ct/) · [Physics Lab](https://musetee.org/playgrounds/prism-ct/physics.html) · [Compare reconstructions](https://musetee.org/playgrounds/prism-ct/reconstruction.html)

The demo illustrates scan geometry, beam hardening and noise. Its circular FDK animation is a teaching example. The lesion study below uses helical scans.

<details>
<summary>Preview the interactive scanner</summary>

[![Open the circular scan animation and explore the reconstruction tools.](docs/assets/prism_ct_hero.png)](https://musetee.org/playgrounds/prism-ct/)

</details>

## Example study

### Does a higher AUC mean a clearer lesion?

In the primary task, a 6 mm lesion was 10 HU brighter than the surrounding tissue. We placed it at six sites in the posterior fossa of the Closed-Dome head and simulated eight tube starting angles. The wide-cone protocol used 320 detector rows, a 9.17° half-cone angle and pitch 1.0.

![Ground truth, WFBP and FS-Hybrid with and without the target. The last row shows the lesion signal after subtraction.](docs/assets/example_slices.png)

*At this site and 0° starting angle, WFBP produced the darkest background of the 48 combinations. Subtracting the lesion-free image reveals nearly the same lesion signal in both methods. This illustration uses a noiseless 70 keV scan.*

### A steadier background improved pooled detection

The primary observer (NPW) compares image values with a fixed brain reference. For this observer, FS-Hybrid reduced the variation in background CT values. Across sites and angles, that made lesion-present and lesion-absent scores easier to separate.

| Closed-Dome head, 6 mm, +10 HU | WFBP | FS-Hybrid |
|:--|--:|--:|
| Range of background error across sites and angles | 50.1 HU | **5.6 HU** |
| Recovered lesion contrast (truth 9.21 HU) | 8.72 HU | 8.77 HU |
| AUC, all sites and angles pooled | 0.701 | **0.995** |
| Detectability *d*′, all sites and angles pooled | 0.67 | **3.59** |
| AUC, same site and angle | 1.000 | 0.999 |
| Detectability *d*′, same site and angle | **5.90** | 4.69 |

At a fixed site and angle, both AUCs were close to 1. The detectability index *d*′, which measures score separation relative to variability, fell from 5.90 to 4.69 with FS-Hybrid as lesion-scale noise increased.

**What explains the gain?** Replacing only the WFBP background offsets with those from FS-Hybrid raised pooled AUC from 0.701 to 0.999. The WFBP lesion signal and noise stayed unchanged.

### How the comparison changes across conditions

![Background errors by site and tube angle, with pooled and matched detectability.](docs/assets/study_mechanism.png)

*Each point on the left represents one starting angle in a noiseless 120 kVp scan after beam hardening correction. The right panel compares pooled and matched scores.*

For the primary observer, the pooled AUC difference was +0.293 (95% CI +0.291 to +0.296, before rounding). The mean difference within matched conditions was −0.0008 (95% CI −0.0016 to −0.0002).

![Pooled AUC differences between FS-Hybrid and WFBP across three model observers and four scan settings.](docs/assets/study_conditions.png)

*FS-Hybrid minus WFBP, with 95% confidence intervals. The primary dataset uses six sites. The other rows use two. At those same two sites, the wide-cone NPW gain was +0.267.*

- **Observer.** The advantage shrank or reversed when the observer estimated the local background (center-surround) or attenuated low frequencies with an eye filter (NPWE).
- **Geometry.** In the two narrow-cone controls, the NPW gain fell to +0.002 and +0.004.
- **Lesion contrast.** For 6 mm lesions at sites S0 and S2, the gain fell from +0.263 at +10 HU to +0.096 at +20 HU. Increasing diameter to 14 mm had less effect.

<details>
<summary>Study limits and other findings</summary>

- **Simulation only.** Two digital heads, no patients, no human readers, no commercial scanner. X-ray scatter, motion and focal-spot size are not modeled.
- **A stress test by design.** The wide cone and pitch 1.0 were chosen to produce strong artifacts. WFBP error was highest at pitch 1.0 among the three pitches tested.
- **Intervals cover noise only.** They hold for these anatomies, sites and angles, with no correction for multiple comparisons.
- **FS-Hybrid has its own artifacts.** It inherits part of a small false dark spot that Exact 1-PI leaves in uniform tissue of the FORBILD head.
- **Different regions in the second head.** The FORBILD sites lie at the skull base near the orbits, not in the posterior fossa.

</details>

## Quick start

Use Python 3.10 or later. No GPU or patient data is needed.

```bash
git clone --recurse-submodules https://github.com/musetee/prism-ct.git
cd prism-ct
python -m pip install -e ".[dev]"
python scripts/fetch_forbild.py
bash scripts/smoke_repro.sh
```

The fetch step downloads the FORBILD definition from a fixed commit and checks its SHA-256. It is not redistributed here because its sources state no licence. Without it, the FORBILD tests are skipped.

## Reproducibility

The [study guide](studies/lesion_detectability/README.md) includes the scan design, random seeds and GPU commands. Across five datasets, 5,888 noisy scans yielded 23,552 volumes and 110,592 observer scores. Each of the 36,864 score records holds three scores.

| What you check | Command | Time on 4 CPU cores |
|:--|:--|:--|
| Reported values against the released results (159 checks) | `bash scripts/reproduce_study.sh values` | seconds |
| All 22 statistics tables & JSON from the 36,864 score rows | `bash scripts/reproduce_study.sh statistics` | about 2 minutes |
| One noiseless 70 keV scan from phantom to 16 background errors | `bash scripts/reproduce_study.sh scan` | about 4 minutes |
| README data figures (`study_mechanism.png`, `study_conditions.png`) | `python scripts/plot_study_figures.py` | seconds |

### What can I reproduce?

- **CPU.** Recompute the score statistics and confidence intervals. Check 16 background errors from one noiseless scan against the archived GPU results within 0.02 HU. The plotting command redraws the two statistical figures.
- **GPU.** Running the noisy 120 kVp scans, two-pass bone beam hardening correction and 3D reconstructions from scratch requires CUDA and `diffct >= 2.5.4`. The study used FP32 with TF32 disabled.
- **Data limits.** The raw 3D cache is excluded. You can check the reported mechanism values, but recomputing them requires rebuilding the cache. Only comparison values are included for the WFBP parameter sweep and FreeCT_wFBP adaptation.

The [earlier geometry benchmark](docs/geometry-benchmark.md) covers circular and iterative reconstruction. Its results are separate from the helical lesion study.

## Citation and license

[PRISM-CT v0.2.0 on Zenodo](https://doi.org/10.5281/zenodo.25641957) · [Citation metadata](CITATION.cff) · [Apache 2.0](LICENSE) · [Third-party notices](NOTICE)

*A task-based framework for evaluating low-contrast lesion detectability in simulated wide-cone helical head CT.*
