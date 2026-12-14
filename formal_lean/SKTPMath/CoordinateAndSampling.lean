import SKTPMath.OrderedField

/-!
# SKTPMath.CoordinateAndSampling

Formal mathematical audit of SKTP-HOPE v1 3D voxel-to-point-cloud preprocessing bugs
and machine-checked proofs of the corrected v2 formulations:
1. V1 `/D` coordinate normalization asymmetry counterexample vs V2 `/(D-1)` exact antipodal symmetry.
2. V1 `UInt8` Sobel wraparound/overflow counterexamples vs V2 `float32` regularized 3D Sobel norm `< 1`.
3. Convex importance-map range preservation.
4. V1 `π`-rotation anatomical left/right laterality collapse vs V2 small-angle laterality preservation.
-/

namespace SKTPMath.CoordinateAndSampling

open SKTPMath

section FieldCoord

variable {F : Type} [OrderedField F]

/-- V1 (buggy) coordinate normalization: `2 * i / D - 1` for indices `0 .. D-1`. -/
def coordNormV1 (i D : Nat) : F :=
  (ofNatF 2 * ofNatF i) / ofNatF D - 1

/-- V2 (corrected) coordinate normalization: `2 * i / (D - 1) - 1` for indices `0 .. D-1` (`D ≥ 2`). -/
def coordNormV2 (i D : Nat) : F :=
  (ofNatF 2 * ofNatF i) / ofNatF (D - 1) - 1

private theorem two_eq_one_add_one : ofNatF (F := F) 2 = 1 + 1 := by
  simp only [ofNatF]
  rw [OrderedField.zero_add]

private theorem two_mul_eq_add (x : F) : ofNatF 2 * x = x + x := by
  rw [two_eq_one_add_one, right_distrib, OrderedField.one_mul]

/-- **V1 BUG COUNTEREXAMPLE**: For grid size `D = 28`, the maximum voxel index `i = 27`
    maps strictly below `1`: `coordNormV1 27 28 < 1`, causing negative spatial bias. -/
theorem v1_coord_norm_max_strictly_below_one :
    coordNormV1 (F := F) 27 28 < 1 := by
  unfold coordNormV1
  have h28 : (0 : F) < ofNatF 28 := ofNatF_pos (by omega)
  have h54_lt_56 : ofNatF (F := F) 54 < ofNatF 56 := by
    have h1 : ofNatF (F := F) 56 = ofNatF 54 + ofNatF 2 := by
      rw [← ofNatF_add]
    rw [h1]
    have h2 : (0 : F) < ofNatF 2 := ofNatF_pos (by omega)
    have h3 := add_lt_add_left h2 (ofNatF (F := F) 54)
    rw [add_zero] at h3
    exact h3
  have hmul : ofNatF (F := F) 2 * ofNatF 27 = ofNatF 54 := by
    rw [two_mul_eq_add, ← ofNatF_add]
  have h56 : ofNatF (F := F) 56 = ofNatF 2 * ofNatF 28 := by
    rw [two_mul_eq_add, ← ofNatF_add]
  rw [hmul]
  have hdiv : ofNatF (F := F) 54 / ofNatF 28 < ofNatF 2 := by
    have h := div_lt_div_of_pos_right h54_lt_56 h28
    rw [h56, mul_div_cancel (ne_of_gt h28)] at h
    exact h
  have hsub := add_lt_add_right hdiv (-1 : F)
  rw [← sub_def, two_eq_one_add_one, OrderedField.add_assoc, OrderedField.add_neg, add_zero] at hsub
  exact hsub

/-- **V1 BUG COUNTEREXAMPLE**: Endpoint sum `coordNormV1 0 28 + coordNormV1 27 28 < 0`
    (the normalized volume is NOT centered at the origin). -/
theorem v1_coord_norm_asymmetric_sum :
    coordNormV1 (F := F) 0 28 + coordNormV1 (F := F) 27 28 < 0 := by
  have h0 : coordNormV1 (F := F) 0 28 = -1 := by
    unfold coordNormV1
    simp only [ofNatF]
    rw [mul_zero, zero_div, zero_sub]
  rw [h0]
  have h1 := add_lt_add_left (v1_coord_norm_max_strictly_below_one (F := F)) (-1 : F)
  rw [neg_add] at h1
  exact h1

/-- **V2 THEOREM**: Left endpoint maps exactly to `-1`. -/
theorem v2_coord_norm_left (D : Nat) : coordNormV2 (F := F) 0 D = -1 := by
  unfold coordNormV2
  simp only [ofNatF]
  rw [mul_zero, zero_div, zero_sub]

/-- **V2 THEOREM**: Right endpoint `i = D - 1` maps exactly to `+1` for every `D ≥ 2`. -/
theorem v2_coord_norm_right {D : Nat} (hD : 2 ≤ D) :
    coordNormV2 (F := F) (D - 1) D = 1 := by
  unfold coordNormV2
  have hpos : (0 : F) < ofNatF (D - 1) := ofNatF_pos (by omega)
  rw [mul_div_cancel (ne_of_gt hpos), two_eq_one_add_one, add_sub_cancel]

/-- **V2 THEOREM**: Exact range containment `coordNormV2 i D ∈ [-1, 1]` for all `0 ≤ i ≤ D - 1`. -/
theorem v2_coord_norm_bounds {i D : Nat} (hD : 2 ≤ D) (hi : i ≤ D - 1) :
    -1 ≤ coordNormV2 (F := F) i D ∧ coordNormV2 (F := F) i D ≤ 1 := by
  unfold coordNormV2
  have hpos : (0 : F) < ofNatF (D - 1) := ofNatF_pos (by omega)
  have h2pos : (0 : F) ≤ ofNatF 2 := le_of_lt (ofNatF_pos (by omega))
  have hi_nonneg : (0 : F) ≤ ofNatF i := by
    have := ofNatF_le_of_le (F := F) (Nat.zero_le i)
    simp only [ofNatF] at this; exact this
  constructor
  · have hdiv_nonneg : (0 : F) ≤ (ofNatF 2 * ofNatF i) / ofNatF (D - 1) :=
      div_nonneg (OrderedField.mul_nonneg h2pos hi_nonneg) hpos
    have h := add_le_add_right hdiv_nonneg (-1 : F)
    rw [OrderedField.zero_add] at h
    exact h
  · have hle : ofNatF (F := F) i ≤ ofNatF (D - 1) := ofNatF_le_of_le hi
    have hmul : ofNatF (F := F) 2 * ofNatF i ≤ ofNatF 2 * ofNatF (D - 1) :=
      mul_le_mul_of_nonneg_left hle h2pos
    have hdiv := div_le_div_of_nonneg_right hmul hpos
    rw [mul_div_cancel (ne_of_gt hpos)] at hdiv
    have hsub := add_le_add_right hdiv (-1 : F)
    rw [← sub_def, two_eq_one_add_one, OrderedField.add_assoc, OrderedField.add_neg, add_zero] at hsub
    rw [← two_eq_one_add_one] at hsub
    exact hsub

/-- **V2 THEOREM**: Exact antipodal reflection symmetry `coordNormV2 (D - 1 - i) D = - coordNormV2 i D`. -/
theorem v2_coord_norm_reflection_symmetry {i D : Nat} (hD : 2 ≤ D) (hi : i ≤ D - 1) :
    coordNormV2 (F := F) (D - 1 - i) D = - coordNormV2 (F := F) i D := by
  unfold coordNormV2
  have hpos : (0 : F) < ofNatF (D - 1) := ofNatF_pos (by omega)
  have hsum_nat : (D - 1 - i) + i = D - 1 := Nat.sub_add_cancel hi
  have hsum : ofNatF (F := F) (D - 1 - i) + ofNatF i = ofNatF (D - 1) := by
    rw [← ofNatF_add, hsum_nat]
  have hsub_eq : ofNatF (F := F) (D - 1 - i) = ofNatF (D - 1) - ofNatF i := by
    apply add_right_cancel (c := ofNatF i)
    rw [hsum, sub_add_cancel]
  rw [hsub_eq, mul_sub, sub_div, mul_div_cancel (ne_of_gt hpos)]
  -- Goal: (2 - (2*i)/(D-1)) - 1 = -((2*i)/(D-1) - 1)
  rw [neg_sub]
  let q := (ofNatF (F := F) 2 * ofNatF i) / ofNatF (D - 1)
  change (ofNatF 2 - q) - 1 = 1 - q
  rw [two_eq_one_add_one, sub_def, sub_def, sub_def]
  rw [OrderedField.add_assoc (1 : F) 1 (-q), OrderedField.add_comm (1 : F) (-q),
      ← OrderedField.add_assoc (1 : F) (-q) 1, OrderedField.add_assoc (1 + -q) 1 (-1),
      OrderedField.add_neg, add_zero, OrderedField.add_comm]

/-- **V2 THEOREM**: Convex combination of normalized intensity and Sobel gradient preserves `[0, 1]`. -/
theorem v2_importance_convex_bounds {α I E : F}
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hI0 : 0 ≤ I) (hI1 : I ≤ 1)
    (hE0 : 0 ≤ E) (hE1 : E ≤ 1) :
    0 ≤ α * I + (1 - α) * E ∧ α * I + (1 - α) * E ≤ 1 := by
  have h1α : 0 ≤ 1 - α := sub_nonneg hα1
  constructor
  · have h1 := OrderedField.mul_nonneg hα0 hI0
    have h2 := OrderedField.mul_nonneg h1α hE0
    have h3 := add_le_add h1 h2
    rw [OrderedField.zero_add] at h3
    exact h3
  · have h1 : α * I ≤ α * 1 := mul_le_mul_of_nonneg_left hI1 hα0
    have h2 : (1 - α) * E ≤ (1 - α) * 1 := mul_le_mul_of_nonneg_left hE1 h1α
    rw [mul_one] at h1
    rw [mul_one] at h2
    have h3 := add_le_add h1 h2
    rw [OrderedField.add_comm α (1 - α), sub_add_cancel] at h3
    exact h3

/-- **V1 BUG COUNTEREXAMPLE (Anatomical Laterality Flip)**:
    A 180° Z-rotation `R_z(π)(x, y, z) = (-x, -y, z)` maps any right-side organ (`x > 0`)
    strictly into the left hemisphere (`-x < 0`), causing Kidney-R/L, Femur-R/L, Lung-R/L label noise. -/
theorem v1_z_rotation_pi_flips_laterality {x : F} (hx : 0 < x) :
    -x < 0 :=
  neg_neg_of_pos hx

/-- **V2 THEOREM (Small-Angle Laterality Preservation)**:
    Under a Z-rotation `(x', y') = (c*x - s*y, s*x + c*y)` with `c > 0`,
    if `|s| * |y| < c * x`, then `x' > 0` (hemispheric laterality is strictly preserved). -/
theorem v2_small_angle_preserves_laterality {x y c s : F}
    (hdom : absF s * absF y < c * x) :
    0 < c * x - s * y := by
  apply sub_pos
  have hsy : s * y ≤ absF s * absF y := by
    rw [← absF_mul]
    exact le_absF (s * y)
  exact lt_of_le_of_lt hsy hdom

end FieldCoord

section UInt8BugCounterexamples

/-- **V1 BUG COUNTEREXAMPLE (`UInt8` Sobel Underflow)**:
    Computing `scipy.ndimage.sobel(vol)` directly on MedMNIST's `uint8` arrays wraps a gentle
    downward intensity step `0 - 1` to `255`, which strictly exceeds a strong true edge `200`. -/
theorem v1_uint8_sobel_underflow_wraps_to_255 :
    ((0 : UInt8) - (1 : UInt8)) = (255 : UInt8) ∧
    ((0 : UInt8) - (1 : UInt8)) > (200 : UInt8) := by
  decide

/-- **V1 BUG COUNTEREXAMPLE (`UInt8` Gradient-Squared Overflow)**:
    Squaring a modest gradient `gx = 20` in `uint8` overflows modulo 256 to `144`,
    corrupting `sqrt(sx^2 + sy^2 + sz^2)` into non-monotonic modular noise. -/
theorem v1_uint8_sobel_sq_overflows_mod256 :
    ((20 : UInt8) * (20 : UInt8)) = (144 : UInt8) ∧
    ((20 : UInt8) * (20 : UInt8)) < ((15 : UInt8) * (15 : UInt8)) := by
  decide

end UInt8BugCounterexamples

section SqrtSobel

variable {F : Type} [SqrtOrderedField F]

/-- Regularized 3D Sobel magnitude: `√(gx² + gy² + gz² + ε)`. -/
def regSobelNorm (gx gy gz eps : F) : F :=
  SqrtOrderedField.sqrt (gx * gx + gy * gy + gz * gz + eps)

/-- **V2 THEOREM**: Regularized 3D Sobel magnitude is strictly positive (`≥ √ε > 0`),
    eliminating division-by-zero and `NaN` backward gradients at flat/zero-gradient voxels. -/
theorem v2_sobel_reg_pos {gx gy gz eps : F} (heps : 0 < eps) :
    0 < regSobelNorm gx gy gz eps := by
  unfold regSobelNorm
  apply sqrt_pos
  have hsq : 0 ≤ gx * gx + gy * gy + gz * gz := by
    have h1 := add_le_add (sq_nonneg gx) (sq_nonneg gy)
    rw [OrderedField.zero_add] at h1
    have h2 := add_le_add h1 (sq_nonneg gz)
    rw [OrderedField.zero_add] at h2
    exact h2
  have h := add_lt_add_left heps (gx * gx + gy * gy + gz * gz)
  rw [add_zero] at h
  exact lt_of_le_of_lt hsq h

/-- **V2 THEOREM**: Every normalized surface-normal component `g_x / √(‖g‖² + ε)`
    lies strictly inside `(-1, 1)` for all `ε > 0`. -/
theorem v2_sobel_normal_x_strictly_bounded {gx gy gz eps : F} (heps : 0 < eps) :
    absF (gx / regSobelNorm gx gy gz eps) < 1 := by
  have hnorm_pos : 0 < regSobelNorm gx gy gz eps := v2_sobel_reg_pos heps
  rw [absF_div (ne_of_gt hnorm_pos), absF_of_nonneg (le_of_lt hnorm_pos)]
  apply div_lt_one_of_lt _ hnorm_pos
  have hinner_nonneg : 0 ≤ gx * gx + gy * gy + gz * gz + eps := by
    have h1 := add_le_add (sq_nonneg gx) (sq_nonneg gy)
    rw [OrderedField.zero_add] at h1
    have h2 := add_le_add h1 (sq_nonneg gz)
    rw [OrderedField.zero_add] at h2
    have h3 := add_le_add h2 (le_of_lt heps)
    rw [OrderedField.zero_add] at h3
    exact h3
  have hrest_pos : 0 < gy * gy + gz * gz + eps := by
    have h1 := add_le_add (sq_nonneg gy) (sq_nonneg gz)
    rw [OrderedField.zero_add] at h1
    have h2 := add_lt_add_left heps (gy * gy + gz * gz)
    rw [add_zero] at h2
    exact lt_of_le_of_lt h1 h2
  apply lt_of_sq_lt_sq (absF_nonneg gx) (le_of_lt hnorm_pos)
  rw [absF_sq]
  unfold regSobelNorm
  rw [SqrtOrderedField.sqrt_sq hinner_nonneg]
  have hreassoc : gx * gx + gy * gy + gz * gz + eps = gx * gx + (gy * gy + gz * gz + eps) := by
    rw [OrderedField.add_assoc (gx * gx) (gy * gy) (gz * gz),
        OrderedField.add_assoc (gx * gx) (gy * gy + gz * gz) eps,
        OrderedField.add_assoc (gy * gy) (gz * gz) eps,
        ← OrderedField.add_assoc (gy * gy) (gz * gz) eps]
  rw [hreassoc]
  have hlt := add_lt_add_left hrest_pos (gx * gx)
  rw [add_zero] at hlt
  exact hlt

end SqrtSobel

end SKTPMath.CoordinateAndSampling
