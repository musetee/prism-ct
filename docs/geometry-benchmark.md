# Earlier geometry benchmark

This benchmark came before the [lesion detectability study](../studies/lesion_detectability/README.md). It measured reconstruction error, not lesion detection. Its code and results are kept for reference.

## What it compared

- **Methods:** circular FDK, WFBP, WFBP with matched slice thickness, Exact 1-PI, FS-Hybrid, and the iterative methods CGLS and PWLS-Huber.
- **Heads:** Closed-Dome and FORBILD, at 70 keV and with a 120 kVp spectrum.
- **Settings:** 64 to 320 detector rows and pitch 0.55 to 1.35. Further runs covered slice thickness, noise and run time.

The results are in [`visuals/benchmark_summary.json`](../visuals/benchmark_summary.json).

## Read the numbers with care

- **They are not evidence for the lesion study.** They use a different task, mostly one starting angle and other noise samples.
- **Precision differs.** These runs did not turn off TF32, a reduced-precision mode of the GPU. The later study found that TF32 can change Exact 1-PI by up to 4.21 HU and FS-Hybrid by up to 0.63 HU, and turned it off. The repeated values are in [`fp32_recheck.json`](../studies/lesion_detectability/results/checks/fp32_recheck.json).
- **Circular FDK is a reference for geometry only.** Commercial wide-volume scanners apply their own cone-beam corrections.

## Run it

These steps need a CUDA GPU and the `iterative` extra.

```bash
python -m pip install -e ".[dev,iterative]"
python src/scripts/run_head_ct_benchmark.py --task stage1 --phantom closed_dome --out-dir outputs/
python src/scripts/run_head_ct_benchmark.py --task stage2 --phantom closed_dome --out-dir outputs/
python src/scripts/run_head_ct_benchmark.py --task ssp --out-dir outputs/
```

On a CPU, `python scripts/generate_data_figures.py` redraws its figures from the JSON file. `python scripts/verify_against_rtk.py` compares the ray integration with the RTK toolkit and needs `itk-rtk`.
