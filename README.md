<h1 align="center">
  <a name="prism-ct" href="https://musetee.org/playgrounds/prism-ct/"><img src="docs/assets/prism_ct_hero.png" width="100%" alt="PRISM-CT. Simulate a scan, evaluate the reconstruction. Open interactive demo"></a>
</h1>

<p align="center">
  <a href="https://musetee.org/playgrounds/prism-ct/">Interactive demo</a> · <a href="https://musetee.org/playgrounds/prism-ct/physics.html">Physics Lab</a> · <a href="https://musetee.org/playgrounds/prism-ct/reconstruction.html">Reconstruction</a><br>
  <a href="README.md"><strong>English</strong></a> ·
  <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-364651.svg?labelColor=25282a" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Python-%3E%3D3.10-364651.svg?labelColor=25282a" alt="Python 3.10 or later">
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-CPU_tests-364651.svg?labelColor=25282a" alt="CPU tests"></a>
  <a href="studies/lesion_detectability/README.md"><img src="https://img.shields.io/badge/Study-Data_%26_code-364651.svg?labelColor=25282a" alt="Study data and code"></a>
</p>

**When a CT reconstruction scores better at finding lesions, what improved?** PRISM-CT simulates wide-cone helical scans of a digital head, reconstructs them with four methods, and separates two explanations: a clearer lesion or a steadier background.

[See the result](#a-steadier-background-not-a-clearer-lesion) · [Know its limits](#when-does-the-gain-disappear) · [Run the checks](#quick-start) · [Get the data](studies/lesion_detectability/README.md)

> **Interactive demo:** The banner above and the [web demo](https://musetee.org/playgrounds/prism-ct/) are for teaching and visual exploration of CT geometry, beam hardening, and circular FDK reconstruction. They are **not** study evidence for the wide-cone helical paper below; every number in this README comes from the [released study data](studies/lesion_detectability/results).

## A steadier background, not a clearer lesion

The two methods below reconstruct the same scan. The brain around the lesion should have one uniform gray level. Weighted filtered backprojection (WFBP) leaves a dark area there. The frequency-split hybrid (FS-Hybrid) removes most of it. Subtracting the scan without the lesion shows almost the same lesion signal for both.

![Head slices without and with a 6 mm lesion. WFBP shows a dark area at the lesion site, FS-Hybrid does not. The lesion signal is nearly the same.](docs/assets/example_slices.png)

*Illustration: one noiseless 70 keV scan at a starting angle of 0°. This is an extreme case, with the darkest WFBP background of all 48 site and angle pairs.*

### What does that do to detection?

Three model observers scored 5,888 noisy scans across five datasets (23,552 3D reconstructions, 110,592 observer scores; 36,864 rows in the released score tables). The primary task was a 6 mm, +10 HU lesion at six sites in the posterior fossa and eight tube starting angles.

| Closed-Dome head, 6 mm, +10 HU | WFBP | FS-Hybrid |
|:--|--:|--:|
| Range of background error across sites and angles | 50.1 HU | **5.6 HU** |
| Recovered lesion contrast (truth 9.21 HU) | 8.72 HU | 8.77 HU |
| AUC, all sites and angles pooled | 0.701 | **0.995** |
| Detectability *d*′, all sites and angles pooled | 0.67 | **3.59** |
| AUC, same site and angle | 1.000 | 0.999 |
| Detectability *d*′, same site and angle | **5.90** | 4.69 |

The pooled gain in AUC was +0.293 (95% CI 0.291 to 0.296, computed before rounding). At a fixed site and angle the order reversed: mean within-stratum AUC was 1.000 vs. 0.999 (difference −0.0008, 95% CI −0.0016 to −0.0002), and *d*′ fell from 5.90 to 4.69 because FS-Hybrid carries more low-frequency noise.

![Background error by site and starting angle, and pooled against matched detectability for WFBP and FS-Hybrid.](docs/assets/study_mechanism.png)

*(a) Each marker is one starting angle, 120 kVp with bone beam-hardening correction, no noise. (b) Pooled values compare lesions across sites and angles. Matched values compare them at the same site and angle.*

### How do we know it is the background?

Replacing only the background offset of WFBP with that of FS-Hybrid raised its pooled AUC from 0.701 to 0.999. Lesion signal and noise stayed the same. The background alone was enough to explain the gain.

## When does the gain disappear?

It depends on the observer, the cone angle, and lesion contrast. The gain is large for an observer that judges brightness against a fixed brain reference (NPW). It vanishes or reverses for observers that estimate the background locally (center-surround) or suppress low frequencies (NPWE). It shrinks to +0.002 and +0.004 at a narrow cone, and narrows with higher lesion contrast (+0.096 at +20 HU vs. +0.263 at +10 HU for 6 mm across S0 and S2, while increasing diameter to 14 mm changes it much less).

![Pooled AUC difference between FS-Hybrid and WFBP for three observers in four settings.](docs/assets/study_conditions.png)

*FS-Hybrid minus WFBP, pooled AUC with 95% confidence intervals. The primary dataset has six sites, every other row has two. For a like-for-like comparison of cone angles, the wide-cone value at the same two sites is +0.267.*

**What the study does not show**

- **Simulation only.** Two digital heads, no patients, no human readers, no commercial scanner. X-ray scatter, motion and focal-spot size are not modeled.
- **A stress test by design.** The wide cone and pitch 1.0 were chosen to produce strong artifacts. WFBP error was highest at pitch 1.0 among the three pitches tested.
- **Intervals cover noise only.** They hold for these anatomies, sites and angles, with no correction for multiple comparisons.
- **FS-Hybrid has its own artifacts.** It inherits part of a small false dark spot that Exact 1-PI leaves in uniform tissue of the FORBILD head.
- **Different regions in the second head.** The FORBILD sites lie at the skull base near the orbits, not in the posterior fossa.

## How the study works

1. **Define the anatomy.** Closed-Dome is the primary head. The [FORBILD head](https://www.dkfz.de/en/x-ray-imaging-and-computed-tomography/head-phantom) tests a second anatomy.
2. **Simulate the scan.** Rays are integrated through continuous shapes in double precision, so no reconstruction method shares a voxel grid with the simulator. The primary geometry has 320 rows, a 9.17° half-cone angle, pitch 1.0 and a 120 kVp spectrum.
3. **Reconstruct four ways from the same projections.** WFBP, WFBP with matched slice thickness, Exact 1-PI (Katsevich) and FS-Hybrid, which takes low frequencies from Exact 1-PI and high frequencies from WFBP.
4. **Score and separate.** Three model observers score every image. Comparing pooled with matched pairs, and exchanging mean images, noise and background offsets, shows where a gain comes from.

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

## Reproduce the numbers

| What you check | Command | Time on 4 CPU cores |
|:--|:--|:--|
| Reported values against the released results (159 checks) | `bash scripts/reproduce_study.sh values` | seconds |
| All 22 statistics tables & JSON from the 36,864 score rows | `bash scripts/reproduce_study.sh statistics` | about 2 minutes |
| One noiseless 70 keV scan from phantom to 16 background errors | `bash scripts/reproduce_study.sh scan` | about 4 minutes |
| README data figures (`study_mechanism.png`, `study_conditions.png`) | `python scripts/plot_study_figures.py` | seconds |

**Reproducibility scope**

- **CPU only (included here):** verifies all 159 reported values, recomputes all 22 statistics tables and bootstrap CIs from the released observer scores, checks one noiseless 70 keV scan from phantom to 16 GPU-archived background errors (4 sites × 4 methods, tolerance 0.02 HU), redraws the two README data figures (`example_slices.png` can also be regenerated on CPU in ~10 minutes via `python -m forward_recon.example_slices` followed by `--slices`), and runs the CPU test suite.
- **Requires CUDA GPUs and `diffct >= 2.5.4`:** rerunning all 5,888 noisy 120 kVp forward projections, two-pass bone beam-hardening correction, and 23,552 FP32 reconstructions (TF32 disabled), as well as the iterative baselines in the earlier geometry benchmark.
- **Not redistributed in Git:** the raw 3D reconstruction cache (too large for Git, so `mechanism_*.csv` tables are checked against reported values rather than recomputed without the cache), the original WFBP parameter-sweep scripts and GPL-licensed FreeCT\_wFBP adaptation (only their comparison values are included), and the unlicensed FORBILD phantom definition (downloaded on demand by `scripts/fetch_forbild.py` with SHA-256 verification).

See the [study guide](studies/lesion_detectability/README.md) for manifests, random seeds, and full GPU workflow commands.

## Earlier geometry benchmark

The repository began as a benchmark of reconstruction error with circular and iterative methods. Its code and results remain available and are [documented separately](docs/geometry-benchmark.md). They answer a different question and do not support the lesion results above.

## Citation and license

See [CITATION.cff](CITATION.cff) for the authors. The code is licensed under [Apache 2.0](LICENSE). Third-party components are listed in [NOTICE](NOTICE).
