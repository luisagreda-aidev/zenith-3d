---
license: mit
language:
  - en
library_name: pytorch
pipeline_tag: image-classification
tags:
  - medical-imaging
  - 3d-medical-imaging
  - medmnist
  - medmnist3d
  - foundation-model
  - edge-ai
  - onnx
  - int8
  - safetensors
  - lean4
  - formal-verification
  - clifford-algebra
  - tropical-geometry
  - looped-networks
---

# Zenith-3D: Sub-100KB Formally Verified 3D Medical Foundation Models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25175776.svg)](https://doi.org/10.5281/zenodo.25175776)
[![GitHub](https://img.shields.io/badge/GitHub-luisagreda--aidev%2Fzenith--3d-181717?logo=github)](https://github.com/luisagreda-aidev/zenith-3d)
[![Lean 4.36.0](https://img.shields.io/badge/Lean%204-187%20Public%20%2F%20208%20Total%20%7C%200%20sorry-059669.svg)](https://github.com/luisagreda-aidev/zenith-3d/blob/main/formal_lean/SKTPMath/Verification.lean)
[![Edge CPU ONNX](https://img.shields.io/badge/Zero--GPU%20CPU-64.5--109.8%20FPS%20%7C%2069%20KB%20INT8-0284c7.svg)](onnx/edge_cpu_onnx_benchmark.json)
[![Paper PDF](https://img.shields.io/badge/Paper-18pp%20PDF-1d4ed8.svg)](zenith3d_paper_en.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a.svg)](LICENSE)

**Official pretrained weights, 6/6 MedMNIST3D specialist checkpoints, matched `ConvNeXt3D-100K` ablation weights, and zero-GPU ONNX FP32/INT8 edge artifacts** for **Zenith-3D** (*Zenith-3D: Sub-100KB Formally Verified 3D Medical Foundation Models — Dual Voxel--Surface Algebraic Cells, 187 Lean 4 Theorems, and 1,580x Compression Beyond 46M-Parameter 3D ResNets Without GPUs*).

- **Author:** Luis Eduardo Agreda Gonzalez (`1Quant Labs`, Caracas, Venezuela · ORCID [`0009-0005-0761-9337`](https://orcid.org/0009-0005-0761-9337))
- **Preprint (Zenodo DOI):** [`10.5281/zenodo.25175776`](https://doi.org/10.5281/zenodo.25175776) ([English 18 pp. PDF](zenith3d_paper_en.pdf) | [Español 19 pp. PDF](zenith3d_paper_es.pdf))
- **Source Code & 187 Lean 4 Proofs:** [`github.com/luisagreda-aidev/zenith-3d`](https://github.com/luisagreda-aidev/zenith-3d)
- **Companion 2D Framework:** [`Zenith-MedFound` (`doi:10.5281/zenodo.25131443`)](https://doi.org/10.5281/zenodo.25131443)

![Zenith-3D Pareto Efficiency Frontier](figures/fig3_pareto_frontier_3d.png)

---

## Included Artifact Catalog (52 SHA-256 Verified Weight & ONNX Files)

All SHA-256 hashes are audited in [`SHA256_WEIGHTS.txt`](SHA256_WEIGHTS.txt) and raw 292-run benchmark JSON logs are archived in [`results/`](results/).

### 1. Multi-Modal 3D Foundation Models (`pytorch/`, `.safetensors` & `.pt`)

Each foundation checkpoint bundles a single shared backbone pretrained strictly on the official `train` splits of all six MedMNIST3D clinical modalities (`Organ`, `Nodule`, `Fracture`, `Adrenal`, `Vessel`, `Synapse`) across progressive `28^3 -> 64^3` multigrid resolution:

| Checkpoint File | Architecture | Backbone Params | Compression vs. `ResNet-50 3D` (`46.2M`) | Zero-Shot 1-for-6 Test AUC (`64^3`) | Specialist FT 6/6 Mean Test AUC / ACC (`64^3`) |
|---|---|---:|---:|---:|---:|
| `pytorch/zenith3d_medfound_frontier_104k_stage64.safetensors` | `Zenith-3D Frontier` | `100,549` (`104.1K` 11-cls) | **`443x`** (`2,534x` 1-for-6) | **`0.8731`** | **`0.8880` / `80.91%`** (`ECE 0.0914`) |
| `pytorch/zenith3d_medfound_nano_29k_stage64.safetensors` | `Zenith-3D Nano` | `27,423` (`29.2K` 11-cls) | **`1,580x`** (`8,710x` 1-for-6) | **`0.8553`** | **`0.8841` / `80.10%`** (`ECE 0.1156`) |
| `pytorch/convnext3d_medfound_101k_stage64.safetensors` | `ConvNeXt3D-100K` (1:1 Ablation) | `101,267` | `456x` | `0.7588` | `0.8171` / `76.70%` (`ECE 0.1173`) |

*(All 3-seed `64^3` specialist fine-tuned checkpoints across all 6 MedMNIST3D tasks are included in `pytorch/specialists/`, plus `stage28` checkpoints.)*

### 2. Zero-GPU Edge ONNX FP32 & Dynamic INT8 Models (`onnx/`)

Benchmarked live on a consumer Windows 11 Intel 12-logical-core laptop CPU with **zero GPU** (`ONNX Runtime 1.32.0`, `B=1`, 32 real `OrganMNIST3D` clinical test volumes):

| ONNX Artifact | Params | FP32 CPU Latency | FP32 Throughput | FP32 Gzipped OTA | INT8 Gzipped OTA | INT8 Cosine / Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| `onnx/nano_v2_organ28_int8_dyn.onnx.gz` | 20,491 | `0.12 ms` | `8,088.8 FPS` | `75.7 KB` | **`22.3 KB`** | `0.9997` / `96.9%` |
| `onnx/zenith3d_nano_organ28_int8_dyn.onnx.gz` | 29,214 | **`9.11 ms`** | **`109.8 FPS`** | `131.7 KB` | **`68.8 KB`** | `0.9998` / `96.9%` |
| `onnx/zenith3d_nano_64_organ64_int8_dyn.onnx.gz` | 29,214 | **`15.51 ms`** | **`64.5 FPS`** | `132.0 KB` | **`69.1 KB`** | `0.9997` / **`100.0%`** |
| `onnx/zenith3d_frontier_organ28_int8_dyn.onnx.gz` | 104,122 | `23.66 ms` | `42.3 FPS` | `409.2 KB` | `154.6 KB` | **`0.9999`** / `96.9%` |
| `onnx/zenith3d_frontier_64_organ64_int8_dyn.onnx.gz` | 104,122 | **`42.57 ms`** | **`23.5 FPS`** | `410.0 KB` | **`153.5 KB`** | `0.9998` / **`100.0%`** |

![Zero-GPU Edge CPU Deployment Benchmark](figures/fig8_edge_cpu_onnx.png)

![3D Geometric and Volumetric Explanation](figures/fig2_3d_geometric_explanation.png)

---

## Quick Inference (Zero-GPU ONNX Runtime)

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

onnx_path = hf_hub_download(
    repo_id="luisagreda-aidev/zenith-3d",
    filename="onnx/zenith3d_nano_64_organ64_fp32.onnx",
)
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

# point_cloud: [1, 384, 8] float32 Sobel surface cloud; voxel: [1, 1, 64, 64, 64] float32 volume
logits = sess.run(
    ["logits"],
    {
        "point_cloud": np.zeros((1, 384, 8), dtype=np.float32),
        "voxel": np.zeros((1, 1, 64, 64, 64), dtype=np.float32),
    },
)[0]
print("OrganMNIST3D 11-class logits:", logits.shape)
```

---

## Formal Verification & Research Disclaimer

- **Lean 4.36.0 Certificate:** 187 public / 208 total theorems (`0 sorry`, `0` custom axioms) certifying antipodal voxel coordinates, bounded Chebyshev spectral filters, self-loop-free `k`-NN graphs, exact scanner-offset invariance of 3D Tropical morphology, Clifford `Cl+(3,0)` quaternion `SO(3)` isometry, 8-corner trilinear partition of unity, Padé `[2/2]` bounds, and strict Banach fixed-point contraction (`gamma < 1`).
- **Clinical Safety Notice:** These weights are released strictly for academic research and reproducibility under the MIT License and are **not** intended for clinical diagnosis or patient management without prospective multi-center validation and regulatory clearance.
