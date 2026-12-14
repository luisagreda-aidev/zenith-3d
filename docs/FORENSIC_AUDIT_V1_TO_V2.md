# Forensic Audit & Mathematical Upgrade Report: SKTP-HOPE v1 to v2 x Zenith-3D

**Audit Date:** 2026-12-13  
**Legacy Baseline Commit:** `8417464`  
**Formal Proof Engine:** Lean 4.36.0 (`formal_lean/SKTPMath/`, **187 theorems**, `0 sorry`, `0 custom axioms`)

---

## 1. Empirical Val-vs-Test Re-Evaluation of Legacy v1 Checkpoints

Re-evaluating the committed v1 `.pth` checkpoints on the official `OrganMNIST3D` splits (`val = 161`, `test = 610`) directly quantified the root cause of the v1 generalization failures:

| Legacy Checkpoint | Reported Params | Actual Trainable Params | Val Acc | Val AUC | Official Test Acc | Official Test AUC | Val -> Test Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SKTP-HOPE Nano V2` (Ep 46 AUC) | 16,461* | 16,203 | 73.91% | 0.9688 | 60.33% | 0.9159 | **-13.59%** |
| `SKTP-HOPE Nano V2` (Ep 26 ACC) | 16,461* | 16,203 | 76.40% | 0.9665 | 58.52% | 0.9151 | **-17.87%** |
| `SKTP-HOPE Micro V2 Organ` | 20,000 | **86,411** | 72.67% | 0.9699 | 57.38% | 0.9060 | **-15.29%** |
| `SKTP-HOPE Graph Nano Organ` | 17,602 | **34,827** | 73.91% | 0.9763 | 57.70% | 0.9121 | **-16.21%** |
| `HOPE v8 Green Nano V2` (Ep 57 AUC) | 270,864* | 269,483 | 86.96% | 0.9941 | 75.41% | 0.9620 | **-11.55%** |
| `HOPE v8 Green Nano V2` (Ep 38 ACC) | 270,864* | 269,483 | 90.68% | 0.9923 | 76.07% | 0.9642 | **-14.62%** |

*\*v1 counted non-trainable BatchNorm running buffers (`state_dict.values()`), adding +258 buffers to Nano V2 and +1,381 to HOPE v8 Green Nano V2.*

---

## 2. Machine-Checked Lean 4 Forensic Counterexamples & Proven v2 Upgrades

Every mathematical defect discovered in v1 was formalized as an explicit **Lean 4 counterexample theorem**, paired with a **machine-checked soundness theorem** for the v2 x Zenith-3D replacement:

| Domain | Legacy v1 Defect (Lean 4 Counterexample) | v2 x Zenith-3D Upgrade (Lean 4 Theorem) | Implementation |
|---|---|---|---|
| **3D Coordinate Normalization** | `2*i / 28 - 1` maps max index `27` strictly below `1` (`v1_coord_norm_max_strictly_below_one`, `v1_coord_norm_asymmetric_sum`) | `2*i / (D - 1) - 1` maps `[0, D-1]` onto `[-1, 1]` with exact antipodal symmetry (`v2_coord_norm_bounds`, `v2_coord_norm_reflection_symmetry`) | `sktp_hope/data/preprocessing.py` |
| **3D Sobel Edge Extraction** | `scipy.ndimage.sobel(uint8)` wraps `-1` to `255 > 200` and overflows `20^2 = 144 < 15^2` mod 256 (`v1_uint8_sobel_underflow_wraps_to_255`, `v1_uint8_sobel_sq_overflows_mod256`) | Pure `float32` 3D Sobel with regularized norm `√(‖g‖² + ε) > 0` and strictly bounded surface normals `|n_k| < 1` (`v2_sobel_reg_pos`, `v2_sobel_normal_x_strictly_bounded`) | `sktp_hope/data/preprocessing.py` |
| **Anatomical Laterality** | Full `2π` Z-rotation flips right organs (`x > 0`) to left (`-x < 0`), collapsing Kidney/Femur/Lung L/R (`v1_z_rotation_pi_flips_laterality`) | Small-angle laterality-safe rotation (`preserve_laterality=True` on `OrganMNIST3D`) (`v2_small_angle_preserves_laterality`) | `sktp_hope/data/preprocessing.py`, `medmnist3d.py` |
| **Chebyshev Domain Explosion** | For all `x > 1`, `T_3(x) > x`: `T_3(1.2) > 3` (`NoduleDataset`), `T_3(10) = 3970` (`ModelNet40 / 28` bug) (`v1_chebT_three_explodes_outside_unit`, `v1_nodule_scale_1p2_exceeds_3`, `v1_cad_x10_chebT_three_eq_3970`) | Smooth strictly-monotone `RationalSquash` `ψ(z) = z / (1 + |z|) ∈ (-1, 1)` and `AlgebraicSquash` guarantee `|T_1..T_4| ≤ 1` at arbitrary depth with zero dead-gradient clamping (`v2_rationalSquash_strict_mono`, `v2_deep_chebyshev_bounded`) | `sktp_hope/models/operators3d.py` |
| **k-NN Graph Topology & Tropical Morphology** | Naive `cdist.topk(k)` always selects self-loop `j = i` at distance `0`, diluting positive mean neighborhood signal (`v1_self_loop_always_minimal`, `v1_self_loop_dilutes_mean`) | Self-loop-free k-NN (`+1e9` diagonal mask) + **3D Tropical Morphology** (`max - min`), proven **100% invariant to additive CT/MRI scanner brightness drift** (`tropical_gradient_scanner_offset_invariant`, `dual_pooling_sandwich`) | `sktp_hope/models/operators3d.py`, `zenith3d.py` |
| **3D Rotational Geometry (Zenith-3D)** | Unbounded monomials `edge**2` after `ReLU6` broke scale & rotational equivariance | **Clifford `Cl+(3,0)` unit-rotor** sandwich mixing `v' = q v q̃`: proven Euler 4-square norm multiplicativity (`clifford_rotor_normSq_mul`), exact `SO(3)` norm preservation (`clifford_rotor_preserves_normSq`), and exact pairwise k-NN distance isometry (`clifford_rotor_preserves_distSq`) | `sktp_hope/models/operators3d.py` |
| **Looped Recurrent Depth (Zenith-3D)** | Fixed shallow depth or overparameterized 2M-param networks overfitting small splits | Weight-shared `LoopedAlgebraicCell3D` with Banach-contractive damping `h_{k+1} = (1-α)h_k + α γ tanh(Φ(h_k))`: proven strict contraction rate `ρ ∈ [0, 1)`, `ρ^K` geometric decay, unique fixed point, and convex Deep Supervision (`looped3d_one_step_contraction`, `looped3d_k_step_contraction`, `looped3d_fixed_point_unique`, `deep_supervision_convex_bound`) | `sktp_hope/models/zenith3d.py`, `losses.py` |
| **Class-Imbalanced Focal Loss** | Scalar `α` in `HOPE_Graph_Nodule_Best.py` cancelled identically in pos/neg ratio (`v1_focal_constant_alpha_zero_rebalancing`) | True per-class weighting `α_+ = α`, `α_- = 1 - α` strictly amplifies minority gradient (`v2_focal_class_alpha_amplifies_minority`) | `sktp_hope/engine/losses.py` |
| **Classifier Collapse & Paper Arithmetic** | 3-layer activation-free classifier in `HOPE_v8_Nested` collapsed to depth-1 affine map (`v1_three_linear_layers_collapse_to_one`); Eq. (17) summed to `32,000 ≠ 16,461` (`v1_paper_eq17_sum_is_32000_not_16461`, `audit_nano_v2_exact_params`, `audit_micro_v2_exact_params`, `audit_graph_nano_exact_params`) | Nonlinear normalized classifier heads + automated `count_trainable_parameters()` + strict `ZeroLeakageTrainer` blocking `test` leakage and double peeking | `sktp_hope/models/baselines.py`, `engine/trainer.py` |

---

## 3. Repository Hygiene Cleanup

- Removed **233.73 MB** of committed `.pth` binaries (287 files, including 120 exact duplicates and 11 corrupted files — 9 HTML error pages in `SKTP-ZENITH/` and 2 broken archives).
- Eliminated triple directory duplication (`*_Artifacts/`, `SKTP-HOPE/`, `INVESTIGACIÓN SKTP HOPE/`), Windows case-sensitivity collisions, 4 `SyntaxError` scripts, and crashing draft scripts (`ModelNet40`, `5G_Real_CSI`).
- Replaced ad-hoc notebooks with an installable Python package (`pyproject.toml`, `sktp_hope/`), Lean 4 formal library (`formal_lean/`), verified BibTeX (`paper/references.bib`), and automated CI verification (`scripts/verify_all.py`).
