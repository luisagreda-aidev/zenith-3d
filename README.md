# Zenith-3D: Sub-100KB Formally Verified 3D Medical Foundation Models

**Dual Voxel--Surface Algebraic Cells, 187 Lean 4 Theorems, and 1,580x Compression Beyond 46M-Parameter 3D ResNets Without GPUs**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25175776.svg)](https://doi.org/10.5281/zenodo.25175776)
[![Lean 4.36.0](https://img.shields.io/badge/Lean%204.36.0-187%20Public%20%2F%20208%20Total%20%7C%200%20sorry-059669.svg)](formal_lean/SKTPMath/Verification.lean)
[![MedMNIST3D 6/6](https://img.shields.io/badge/MedMNIST3D%206%2F6-0.8880%20AUC%20%7C%2080.91%25%20ACC-1d4ed8.svg)](results/medmnist3d_238_runs.json)
[![Edge CPU ONNX](https://img.shields.io/badge/Zero--GPU%20CPU-64.5--109.8%20FPS%20%7C%2069%20KB%20INT8-0284c7.svg)](results/edge_cpu_onnx_benchmark.json)
[![HuggingFace Weights](https://img.shields.io/badge/HuggingFace-luisagreda--aidev%2Fzenith--3d-f59e0b.svg)](https://huggingface.co/luisagreda-aidev/zenith-3d)
[![Tests & Lint](https://img.shields.io/badge/Pytest%2030%2F30%20%7C%20Ruff-Clean-16a34a.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a.svg)](LICENSE)

**Author:** Luis Eduardo Agreda Gonzalez (`1Quant Labs`, Caracas, Venezuela · ORCID [`0009-0005-0761-9337`](https://orcid.org/0009-0005-0761-9337))
**Preprint DOI (Zenodo):** [`10.5281/zenodo.25175776`](https://doi.org/10.5281/zenodo.25175776) · [English Edition (18 pp.)](paper/latex/zenith3d_paper_en.pdf) | [Edición en Español (19 pp.)](paper/latex/zenith3d_paper_es.pdf)
**Pretrained Weights & Edge ONNX Bundle:** [`huggingface.co/luisagreda-aidev/zenith-3d`](https://huggingface.co/luisagreda-aidev/zenith-3d)
**Companion 2D Framework:** [Zenith-MedFound (`doi:10.5281/zenodo.25131443`)](https://doi.org/10.5281/zenodo.25131443)

---

## Executive Highlights

**Zenith-3D** is the formally verified 3D volumetric successor to `sktp-hope-framework` and 2D `Zenith-MedFound`. Across **292 zero-leakage official sealed-test runs** on all six **MedMNIST3D** clinical modalities (`Organ`, `Nodule`, `Fracture`, `Adrenal`, `Vessel`, `Synapse`), Zenith-3D establishes five audited results:

1. **Sub-100KB Pareto Dominance (443x--1,580x Smaller than ResNet-50 3D):**
   - **`MedFound-3D Frontier (64^3)`** (`104.1K` params, `101.7 KB` raw INT8 / `153.5 KB` gzipped ONNX) achieves **`0.8880` 6/6 mean sealed Test AUC**, **`80.91%` mean ACC**, and **`0.0914` mean ECE**, beating **every one of the 8 official MedMNIST v2 models**---including `46.2M` `ResNet-50 3D` (`0.8633` AUC / `78.03%` ACC) by **`+0.0247 AUC / +2.88% ACC`** and `11.2M` `ResNet-18 ACS` (`79.13%` ACC).
   - **`MedFound-3D Nano (64^3)`** (`29.2K` params, **`1,580x` smaller**, `69.1 KB` gzipped INT8) reaches **`0.8841` mean AUC / `80.10%` ACC**.
   - **Native `28^3` Fairness Proof:** Strictly restricted to `28^3` resolution, `MedFound-3D Frontier FT (28^3)` reaches **`0.8671` AUC / `80.02%` ACC**, still surpassing all 8 official MedMNIST v2 baselines.
   - **Single 1-for-6 3D Foundation Backbone (`2,534x` smaller):** One shared `100.5K`-parameter backbone solves all 6 disparate 3D clinical tasks simultaneously at **`0.8731` zero-shot multi-task Test AUC** (`91.80%` Organ ACC).
2. **Controlled 1:1 Parameter-Matched Ablation (`ConvNeXt3D-100K`):**
   - Under identical `101.3K` budget, data splits, synchronized `SO(3)` augmentation, seeds `{42, 43, 44}`, and `MedFound-3D` curriculum, pure-convolutional `ConvNeXt3D-100K` reaches `0.7507` (scratch `28^3`), `0.7366` (scratch `64^3`), and `0.8171` (`MedFound-3D` FT `64^3`). This isolates both the **`+0.0805` AUC curriculum lift** of `MedFound-3D` and the **`+0.0709` to `+0.1365` AUC architectural advantage** (and `-28%` ECE) of Zenith-3D's dual voxel--surface algebraic geometry.
3. **187 Public (208 Total) Lean 4.36.0 Machine-Checked Theorems (`0 sorry`):**
   - Certifies every v1 forensic counterexample (`uint8` Sobel wraparound/overflow, coordinate asymmetry, deep Chebyshev explosion) and every v2/Zenith-3D operator over any `OrderedField F`: antipodal `[-1, 1]` normalization, bounded Chebyshev `|T_k| <= 1`, self-loop-free `k`-NN (`D_ii = +inf`), exact scanner-offset invariance of 3D Tropical morphology, Clifford `Cl+(3,0)` quaternion rotor `SO(3)` distance isometry, ONNX-native 8-corner trilinear partition of unity, Padé `[2/2]` bounds, and strict Banach fixed-point contraction (`gamma < 1`).
4. **Empirical Verification of Formal Guarantees:**
   - Monotonic hidden-state contraction across all 6/6 modalities (`gamma_bar = 0.827 < 1`, zero divergence up to `K=8`), unlocking **`+0.0255` AUC on `FractureMNIST3D` (`0.7448 -> 0.7703`) purely from test-time compute**; flat AUC under `+/-20%` CT/MRI brightness OOD shift; and `+0.073 / +0.075` AUC superior zero-shot cross-resolution transfer (`28^3 <-> 64^3`) vs. `ConvNeXt3D-100K`.
5. **Real Zero-GPU Edge Execution (Intel Laptop CPU, ONNX Runtime 1.32.0):**
   - Runs at **`109.8 FPS` (`9.11 ms`, `28^3`)** and **`64.5 FPS` (`15.51 ms`, `64^3`)** for `Zenith-3D Nano` (`69.1 KB` gzipped INT8, `100.0%` Top-1 parity) and **`23.5 FPS` (`42.57 ms`, `64^3`)** for `Zenith-3D Frontier` (`153.5 KB` gzipped INT8, `100.0%` Top-1 parity) with zero GPU.

---

## Architecture and 3D Geometric Foundations

![Zenith-3D Architecture and MedFound-3D Multigrid Pipeline](assets/figures/fig1_architecture_3d_pipeline.png)

![3D Geometric and Volumetric Explanation on Real Clinical CT and MRA Scans](assets/figures/fig2_3d_geometric_explanation.png)

---

## Complete 6/6 MedMNIST3D Sealed-Test Benchmark

![6/6 MedMNIST3D Pareto Efficiency Frontier](assets/figures/fig3_pareto_frontier_3d.png)

![Per-Dataset Sealed Test AUC and Accuracy Across All 6 MedMNIST3D Tasks](assets/figures/fig4_per_dataset_sota_bars.png)

All numbers below are 3-seed means (`seeds = [42, 43, 44]`) evaluated strictly once on the sealed official MedMNIST3D `test` splits (`val`-only checkpoint selection). Official 8-model references are verbatim from Yang et al. (*Nature Scientific Data*, 2023).

| Model / Regime | Params | Organ (AUC/ACC) | Nodule | Fracture | Adrenal | Vessel | Synapse | Mean AUC | Mean ACC | ECE |
|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|
| ResNet-18 + 2.5D *(Official)* | 11.2M | .977 / 78.8% | .838 / 83.5% | .587 / 45.1% | .718 / 77.2% | .748 / 84.6% | .634 / 69.6% | 0.7503 | 73.13% | --- |
| ResNet-50 + 2.5D *(Official)* | 23.5M | .974 / 76.9% | .835 / 84.8% | .552 / 39.7% | .732 / 76.3% | .751 / 87.7% | .669 / 73.5% | 0.7522 | 73.15% | --- |
| AutoKeras *(Official)* | NAS | .979 / 80.4% | .844 / 83.4% | .642 / 45.8% | .804 / 70.5% | .773 / 89.4% | .538 / 72.4% | 0.7633 | 73.65% | --- |
| auto-sklearn *(Official)* | AutoML | .977 / 81.4% | **.914 / 87.4%** | .628 / 45.3% | .828 / 80.2% | .910 / 91.5% | .631 / 73.0% | 0.8147 | 76.47% | --- |
| ResNet-18 + ACS *(Official #1 ACC)* | 11.2M | .994 / 90.0% | .873 / 84.7% | .714 / 49.7% | .839 / 75.4% | .930 / 92.8% | .705 / 72.2% | 0.8425 | 79.13% | --- |
| ResNet-50 + ACS *(Official)* | 23.5M | .994 / 88.9% | .886 / 84.1% | .750 / 51.7% | .828 / 75.8% | .912 / 85.8% | .719 / 70.9% | 0.8482 | 76.20% | --- |
| ResNet-18 + 3D *(Official)* | 33.2M | **.996** / 90.7% | .863 / 84.4% | .712 / 50.8% | .827 / 72.1% | .874 / 87.7% | .820 / 74.5% | 0.8487 | 76.70% | --- |
| ResNet-50 + 3D *(Official #1 AUC)* | 46.2M | .994 / 88.3% | .875 / 84.7% | .725 / 49.4% | .828 / 74.5% | .907 / 91.8% | .851 / 79.5% | 0.8633 | 78.03% | --- |
| FairPointNet (`28^3`, Zero-Leak) | 241.7K | .991 / 89.8% | .901 / 85.7% | .596 / 39.9% | .840 / 79.8% | .707 / 88.7% | .519 / 73.0% | 0.7589 | 76.15% | 0.1428 |
| ConvNeXt3D-100K (`Scr. 64^3`) | 101.3K | .993 / 90.0% | .809 / 81.2% | .635 / 46.0% | .789 / 77.9% | .689 / 88.7% | .505 / 73.0% | 0.7366 | 76.12% | 0.1594 |
| ConvNeXt3D-100K (`MedFound FT 64^3`) | 101.3K | .994 / 89.9% | .840 / 82.6% | .608 / 48.8% | .874 / 79.5% | .848 / 84.9% | .739 / 74.5% | 0.8171 | 76.70% | 0.1173 |
| Zenith-3D Frontier (`Scratch 28^3`) | 104.1K | .993 / 89.3% | .895 / 84.6% | .699 / 50.7% | .838 / 79.8% | .936 / 92.2% | .790 / 75.2% | 0.8584 | 78.62% | 0.1086 |
| Zenith-3D Nano (`Scratch 64^3`) | 29.2K | .991 / 87.8% | .879 / 84.3% | .760 / 57.8% | .858 / 74.8% | .950 / 92.8% | .830 / 79.7% | 0.8780 | 79.54% | 0.1122 |
| **MedFound-3D Shared 1-for-6 (`64^3`)** | **100.5K** | .994 / 91.8% | .866 / 82.9% | .759 / 57.9% | .870 / 73.5% | .939 / 92.7% | .811 / 76.7% | **0.8731** | 79.25% | 0.1052 |
| **MedFound-3D Frontier FT (`28^3`)** | **104.1K** | .994 / 90.9% | .898 / 84.4% | .731 / 57.6% | .848 / 79.1% | .952 / 92.6% | .780 / 75.5% | **0.8671** | **80.02%** | 0.1135 |
| **MedFound-3D Nano FT (`64^3`)** | **29.2K** | .992 / 90.4% | .889 / 86.9% | .757 / 56.4% | **.877** / 74.7% | .945 / **93.0%** | .845 / 79.2% | **0.8841** | **80.10%** | 0.1156 |
| **MedFound-3D Frontier FT (`64^3`)** | **104.1K** | .994 / **91.9%** | .883 / 84.7% | **.763 / 59.4%** | .870 / 73.9% | **.955** / 92.8% | **.863 / 82.7%** | **0.8880** | **80.91%** | **0.0914** |

---

## Controlled 1:1 Ablation, Lean 4 Empirical Diagnostics, and Zero-GPU Edge Deployment

![Controlled 1:1 ConvNeXt3D-100K Ablation and Forensic v1 to v2 Audit](assets/figures/fig5_ablation_and_forensic_audit.png)

![Empirical Lean 4 Banach Contraction and Test-Time Compute Scaling](assets/figures/fig6_lean4_banach_ttc.png)

![Clinical Robustness: Scanner OOD, Zero-Shot Multi-Resolution, and ECE Calibration](assets/figures/fig7_ood_multires_ece.png)

![Real Zero-GPU Windows 11 Intel CPU ONNX FP32 and INT8 Deployment](assets/figures/fig8_edge_cpu_onnx.png)

### Real Zero-GPU Local CPU Benchmark (Windows 11, Intel 12 Logical Cores, ONNX Runtime 1.32.0, `B=1`)

| Exported Model | Params | Compression vs. ResNet-50 3D | FP32 CPU Latency | FP32 Throughput | FP32 Gzipped OTA | INT8 Gzipped OTA | INT8 Logit Cosine | INT8 Top-1 Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nano_v2` (`28^3`) | 20,491 | `2,253x` | `0.12 ms` | `8,088.8 FPS` | `75.7 KB` | **`22.3 KB`** | `0.9997` | `96.9%` |
| `zenith3d_nano` (`28^3`) | 29,214 | `1,580x` | **`9.11 ms`** | **`109.8 FPS`** | `131.7 KB` | **`68.8 KB`** | `0.9998` | `96.9%` |
| `zenith3d_micro` (`28^3`) | 59,270 | `779x` | `24.77 ms` | `40.4 FPS` | `240.8 KB` | `102.2 KB` | `0.9998` | **`100.0%`** |
| `zenith3d_frontier` (`28^3`) | 104,122 | `443x` | `23.66 ms` | `42.3 FPS` | `409.2 KB` | `154.6 KB` | **`0.9999`** | `96.9%` |
| `zenith3d_nano` (`64^3`) | 29,214 | `1,580x` | **`15.51 ms`** | **`64.5 FPS`** | `132.0 KB` | **`69.1 KB`** | `0.9997` | **`100.0%`** |
| `zenith3d_frontier` (`64^3`) | 104,122 | `443x` | **`42.57 ms`** | **`23.5 FPS`** | `410.0 KB` | **`153.5 KB`** | `0.9998` | **`100.0%`** |

---

## Reproducibility & Quickstart

```bash
# 1. Install package (Python >= 3.10)
pip install -e .

# 2. Verify all 187 public / 208 total Lean 4.36.0 theorems (0 sorry)
cd formal_lean && lake build && cd ..

# 3. Run unit tests (30/30 passing) and Ruff linter
pytest -q
ruff check sktp_hope tests scripts/generate_publication_figures.py scripts/build_hf_and_edge_benchmark.py

# 4. Regenerate all 8 publication figures (vector PDF + 300-DPI PNG) from audited JSONs
python scripts/generate_publication_figures.py

# 5. Reproduce the complete 6/6 MedMNIST3D zero-leakage suite + MedFound-3D Multigrid
python scripts/run_medfound3d_suite.py --phase all --seeds 42 43 44
```

## Repository Layout

```text
zenith-3d/
├── formal_lean/             # Lean 4.36.0 formal proofs (8 modules, 187 public / 208 total theorems, 0 sorry)
├── sktp_hope/               # Core PyTorch package (Zenith-3D, MedFound-3D, ConvNeXt3D-100K, ONNX export)
├── scripts/                 # Benchmark runners, ConvNeXt3D ablation, CPU ONNX benchmark, figure generator
├── results/                 # Audited JSON artifacts (238 core runs + 54 ConvNeXt3D runs + CPU ONNX bench)
├── assets/figures/          # All 8 vector PDF & 300-DPI PNG publication figures (incl. true 3D explainers)
├── paper/latex/             # Complete 18-page Q1 English LaTeX source, verified BibTeX, and compiled PDF
├── tests/                   # 30 unit/integration tests (SO(3) sync, Lean parity, ONNX export, zero-leakage)
└── docs/                    # Forensic v1 -> v2 audit report and architectural notes
```

## Citation

```bibtex
@misc{agreda2026zenith3d,
  title     = {Zenith-3D: Sub-100KB Formally Verified 3D Medical Foundation Models via Dual Voxel--Surface Algebraic Cells, 187 Lean 4 Theorems, and Multigrid Pretraining},
  author    = {Agreda Gonzalez, Luis Eduardo},
  year      = {2026},
  doi       = {10.5281/zenodo.25175776},
  publisher = {Zenodo},
  url       = {https://github.com/luisagreda-aidev/zenith-3d}
}
```

## License & Research Disclaimer

Released under the [MIT License](LICENSE). All pretrained weights, code, and benchmarks are strictly for academic research and educational reproducibility; they are not cleared for clinical diagnosis or patient care without prospective multi-center validation and regulatory approval.
