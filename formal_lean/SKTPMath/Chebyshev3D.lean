import SKTPMath.OrderedField

/-!
# SKTPMath.Chebyshev3D

Formal mathematical audit of Chebyshev orthogonal polynomial embeddings in SKTP-HOPE:
1. Exact recurrence `T_0 = 1, T_1 = x, T_{n+2} = 2x T_{n+1} - T_n` and closed forms `T_2, T_3, T_4`.
2. Exact range bounds `|T_k(x)| ≤ 1` for `x ∈ [-1, 1]` (`k = 0..4`) via exact algebraic factorizations.
3. Exact parity (`T_2, T_4` even; `T_1, T_3` odd) and discrete symmetric orthogonality.
4. **V1 BUG COUNTEREXAMPLES**: Outside `[-1, 1]`, `T_3(x)` explodes strictly (`T_3(x) > x` for `x > 1`,
   `T_3(6/5) > 3` from `NoduleDataset` `scale=1.2`, and `T_3(10) = 3970` from ModelNet40 `/28` bug!).
5. **V2 IMPROVEMENT**: Smooth strictly-monotone rational squashing `ψ(z) = z / (1 + |z|)` and
   algebraic squashing `σ(z) = z / √(1 + z²)` map ALL `z ∈ F` strictly into `(-1, 1)`, guaranteeing
   `|T_k(ψ(z))| ≤ 1` and `|T_k(σ(z))| ≤ 1` at arbitrary network depth with ZERO dead-gradient clamp.
-/

namespace SKTPMath.Chebyshev3D

open SKTPMath

section FieldChebyshev

variable {F : Type} [OrderedField F]

/-- Exact Chebyshev polynomial of the first kind `T_n(x)` via 3-term recurrence. -/
def chebT : Nat → F → F
  | 0, _ => 1
  | 1, x => x
  | n + 2, x => ofNatF 2 * x * chebT (n + 1) x - chebT n x

private theorem two_def : ofNatF (F := F) 2 = 1 + 1 := by
  simp only [ofNatF]; rw [OrderedField.zero_add]

private theorem three_def : ofNatF (F := F) 3 = ofNatF 2 + 1 := rfl
private theorem four_def : ofNatF (F := F) 4 = ofNatF 3 + 1 := rfl

private theorem two_mul (a : F) : ofNatF 2 * a = a + a := by
  rw [two_def, right_distrib, OrderedField.one_mul]

private theorem four_eq_two_mul_two : ofNatF (F := F) 4 = ofNatF 2 * ofNatF 2 := by
  rw [two_mul, four_def, three_def, two_def, OrderedField.add_assoc]

private theorem eight_eq_two_mul_four : ofNatF (F := F) 8 = ofNatF 2 * ofNatF 4 := by
  rw [two_mul, ← ofNatF_add]

/-- Closed form `T_2(x) = 2x² - 1`. -/
theorem chebT_two (x : F) : chebT 2 x = ofNatF 2 * (x * x) - 1 := by
  change ofNatF 2 * x * x - 1 = ofNatF 2 * (x * x) - 1
  rw [OrderedField.mul_assoc]

/-- Closed form `T_3(x) = 4x³ - 3x`. -/
theorem chebT_three (x : F) : chebT 3 x = ofNatF 4 * (x * (x * x)) - ofNatF 3 * x := by
  change ofNatF 2 * x * (ofNatF 2 * x * x - 1) - x = _
  rw [mul_sub, mul_one]
  have h4 : (ofNatF 2 * x) * (ofNatF 2 * x * x) = ofNatF 4 * (x * (x * x)) := by
    rw [four_eq_two_mul_two]
    calc (ofNatF 2 * x) * (ofNatF 2 * x * x)
        = ((ofNatF 2 * x) * (ofNatF 2 * x)) * x := by rw [← OrderedField.mul_assoc]
      _ = (ofNatF 2 * (x * (ofNatF 2 * x))) * x := by rw [OrderedField.mul_assoc (ofNatF 2) x]
      _ = (ofNatF 2 * (ofNatF 2 * (x * x))) * x := by
            rw [← OrderedField.mul_assoc x (ofNatF 2) x, OrderedField.mul_comm x (ofNatF 2),
                OrderedField.mul_assoc (ofNatF 2) x x]
      _ = ((ofNatF 2 * ofNatF 2) * (x * x)) * x := by rw [← OrderedField.mul_assoc (ofNatF 2) (ofNatF 2)]
      _ = (ofNatF 2 * ofNatF 2) * ((x * x) * x) := by rw [OrderedField.mul_assoc]
      _ = (ofNatF 2 * ofNatF 2) * (x * (x * x)) := by rw [OrderedField.mul_assoc x x x]
  rw [h4, sub_def, sub_def, sub_def, OrderedField.add_assoc, ← neg_add_rev]
  have h3x : ofNatF 2 * x + x = ofNatF 3 * x := by
    rw [three_def, right_distrib, OrderedField.one_mul]
  rw [h3x]

/-- Closed form `T_4(x) = 8x⁴ - 8x² + 1`. -/
theorem chebT_four (x : F) :
    chebT 4 x = ofNatF 8 * ((x * x) * (x * x)) - ofNatF 8 * (x * x) + 1 := by
  change ofNatF 2 * x * chebT 3 x - chebT 2 x = _
  rw [chebT_three, chebT_two, mul_sub]
  have h8a : ofNatF 2 * x * (ofNatF 4 * (x * (x * x))) = ofNatF 8 * ((x * x) * (x * x)) := by
    rw [eight_eq_two_mul_four]
    calc ofNatF 2 * x * (ofNatF 4 * (x * (x * x)))
        = ofNatF 2 * (x * (ofNatF 4 * (x * (x * x)))) := by rw [OrderedField.mul_assoc]
      _ = ofNatF 2 * (ofNatF 4 * (x * (x * (x * x)))) := by
            rw [← OrderedField.mul_assoc x (ofNatF 4), OrderedField.mul_comm x (ofNatF 4),
                OrderedField.mul_assoc (ofNatF 4) x]
      _ = (ofNatF 2 * ofNatF 4) * (x * (x * (x * x))) := by rw [← OrderedField.mul_assoc]
      _ = (ofNatF 2 * ofNatF 4) * ((x * x) * (x * x)) := by rw [← OrderedField.mul_assoc x x (x * x)]
  have h6 : ofNatF 2 * x * (ofNatF 3 * x) = ofNatF 6 * (x * x) := by
    have h6eq : ofNatF (F := F) 6 = ofNatF 2 * ofNatF 3 := by
      rw [two_mul, ← ofNatF_add]
    rw [h6eq]
    calc ofNatF 2 * x * (ofNatF 3 * x)
        = ofNatF 2 * (x * (ofNatF 3 * x)) := by rw [OrderedField.mul_assoc]
      _ = ofNatF 2 * (ofNatF 3 * (x * x)) := by
            rw [← OrderedField.mul_assoc x (ofNatF 3) x, OrderedField.mul_comm x (ofNatF 3),
                OrderedField.mul_assoc (ofNatF 3) x x]
      _ = (ofNatF 2 * ofNatF 3) * (x * x) := by rw [← OrderedField.mul_assoc]
  rw [h8a, h6]
  have h8eq : ofNatF (F := F) 6 * (x * x) + ofNatF 2 * (x * x) = ofNatF 8 * (x * x) := by
    rw [← right_distrib, ← ofNatF_add]
  let A := ofNatF (F := F) 8 * ((x * x) * (x * x))
  let B := ofNatF (F := F) 6 * (x * x)
  let C := ofNatF (F := F) 2 * (x * x)
  change (A - B) - (C - 1) = A - ofNatF 8 * (x * x) + 1
  rw [sub_def, sub_def, sub_def, sub_def, neg_add_rev, neg_neg,
      ← OrderedField.add_assoc (A + -B) (-C) 1,
      OrderedField.add_assoc A (-B) (-C), ← neg_add_rev, h8eq]

-- Parity identities
theorem chebT_two_even (x : F) : chebT 2 (-x) = chebT 2 x := by
  rw [chebT_two, chebT_two, neg_mul_neg]

theorem chebT_three_odd (x : F) : chebT 3 (-x) = - chebT 3 x := by
  rw [chebT_three, chebT_three, neg_mul_neg, neg_mul, mul_neg, mul_neg, neg_sub,
      sub_def, sub_def, neg_neg, OrderedField.add_comm]

theorem chebT_four_even (x : F) : chebT 4 (-x) = chebT 4 x := by
  rw [chebT_four, chebT_four, neg_mul_neg]

/-- Helper: `x ∈ [-1, 1] → 0 ≤ 1 - x²`. -/
theorem one_sub_sq_nonneg {x : F} (hlo : -1 ≤ x) (hhi : x ≤ 1) : 0 ≤ 1 - x * x := by
  have h1 : 0 ≤ 1 - x := sub_nonneg hhi
  have h2 : 0 ≤ 1 + x := by
    have h := OrderedField.add_le_add_left hlo (1 : F)
    rw [OrderedField.add_neg] at h; exact h
  have hfac : (1 - x) * (1 + x) = 1 - x * x := by
    rw [sub_mul, OrderedField.one_mul, OrderedField.left_distrib, mul_one,
        sub_def, neg_add_rev, ← OrderedField.add_assoc,
        OrderedField.add_assoc (1 : F) x (-x), OrderedField.add_neg, add_zero, ← sub_def]
  rw [← hfac]
  exact OrderedField.mul_nonneg h1 h2

/-- **BOUND**: `x ∈ [-1, 1] → T_2(x) ∈ [-1, 1]`. -/
theorem chebT_two_bounds {x : F} (hlo : -1 ≤ x) (hhi : x ≤ 1) :
    -1 ≤ chebT 2 x ∧ chebT 2 x ≤ 1 := by
  rw [chebT_two]
  have h2pos : (0 : F) ≤ ofNatF 2 := le_of_lt (ofNatF_pos (by omega))
  constructor
  · have hnn : 0 ≤ ofNatF 2 * (x * x) := OrderedField.mul_nonneg h2pos (sq_nonneg x)
    have h := add_le_add_right hnn (-1 : F)
    rw [OrderedField.zero_add] at h
    exact h
  · apply le_of_sub_nonneg
    have hfac : 1 - (ofNatF 2 * (x * x) - 1) = ofNatF 2 * (1 - x * x) := by
      rw [mul_sub, mul_one, sub_def, sub_def, neg_add_rev, neg_neg,
          OrderedField.add_comm (-(ofNatF 2 * (x * x))) 1, ← OrderedField.add_assoc,
          ← two_def, ← sub_def]
    rw [hfac]
    exact OrderedField.mul_nonneg h2pos (one_sub_sq_nonneg hlo hhi)

/-- Helper: `x ∈ [-1, 1] → T_3(x) ≤ 1` via `1 - T_3(x) = (1 - x)(2x + 1)² ≥ 0`. -/
private theorem chebT_three_le_one {x : F} (hhi : x ≤ 1) : chebT 3 x ≤ 1 := by
  rw [chebT_three]
  apply le_of_sub_nonneg
  have h2x_sq : (ofNatF 2 * x + 1) * (ofNatF 2 * x + 1) =
      ofNatF 4 * (x * x) + ofNatF 4 * x + 1 := by
    rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
        mul_one, OrderedField.one_mul, mul_one]
    have h4x2 : (ofNatF 2 * x) * (ofNatF 2 * x) = ofNatF 4 * (x * x) := by
      rw [four_eq_two_mul_two]
      calc (ofNatF 2 * x) * (ofNatF 2 * x)
          = ofNatF 2 * (x * (ofNatF 2 * x)) := by rw [OrderedField.mul_assoc]
        _ = ofNatF 2 * (ofNatF 2 * (x * x)) := by
              rw [← OrderedField.mul_assoc x (ofNatF 2) x, OrderedField.mul_comm x (ofNatF 2),
                  OrderedField.mul_assoc]
        _ = (ofNatF 2 * ofNatF 2) * (x * x) := by rw [← OrderedField.mul_assoc]
    have h4x : ofNatF 2 * x + ofNatF 2 * x = ofNatF 4 * x := by
      rw [← right_distrib, ← ofNatF_add]
    rw [h4x2, OrderedField.add_assoc (ofNatF 4 * (x * x)), ← OrderedField.add_assoc (ofNatF 2 * x),
        h4x, ← OrderedField.add_assoc]
  have hfac_hi : (1 - x) * ((ofNatF 2 * x + 1) * (ofNatF 2 * x + 1)) =
      1 - (ofNatF 4 * (x * (x * x)) - ofNatF 3 * x) := by
    rw [h2x_sq, sub_mul, OrderedField.one_mul, OrderedField.left_distrib, OrderedField.left_distrib,
        mul_one]
    have hx4x2 : x * (ofNatF 4 * (x * x)) = ofNatF 4 * (x * (x * x)) := by
      rw [← OrderedField.mul_assoc, OrderedField.mul_comm x (ofNatF 4), OrderedField.mul_assoc]
    have hx4x : x * (ofNatF 4 * x) = ofNatF 4 * (x * x) := by
      rw [← OrderedField.mul_assoc, OrderedField.mul_comm x (ofNatF 4), OrderedField.mul_assoc]
    rw [hx4x2, hx4x]
    have h4sub1 : ofNatF 4 * x + (-x) = ofNatF 3 * x := by
      rw [four_def, right_distrib, OrderedField.one_mul, OrderedField.add_assoc,
          OrderedField.add_neg, add_zero]
    let a := ofNatF (F := F) 4 * (x * x)
    let b := ofNatF (F := F) 4 * x
    let c := ofNatF (F := F) 4 * (x * (x * x))
    change (a + b + 1) - (c + a + x) = 1 - (c - ofNatF 3 * x)
    rw [sub_def, neg_add_rev, neg_add_rev, sub_def, sub_def, neg_add_rev, neg_neg]
    calc (a + b + 1) + ((-c + -a) + -x)
        = (a + -a) + (b + -x) + 1 + -c := by
            rw [OrderedField.add_assoc a b 1,
                ← OrderedField.add_assoc (a + (b + 1)) (-c + -a) (-x),
                OrderedField.add_comm (-c) (-a),
                ← OrderedField.add_assoc (a + (b + 1)) (-a) (-c),
                OrderedField.add_assoc a (b + 1) (-a), OrderedField.add_comm (b + 1) (-a),
                ← OrderedField.add_assoc a (-a) (b + 1),
                OrderedField.add_assoc ((a + -a) + (b + 1)) (-c) (-x),
                OrderedField.add_comm (-c) (-x),
                ← OrderedField.add_assoc ((a + -a) + (b + 1)) (-x) (-c),
                OrderedField.add_assoc (a + -a) (b + 1) (-x),
                OrderedField.add_assoc b 1 (-x), OrderedField.add_comm (1 : F) (-x),
                ← OrderedField.add_assoc b (-x) 1,
                ← OrderedField.add_assoc (a + -a) (b + -x) 1]
      _ = ofNatF 3 * x + 1 + -c := by rw [OrderedField.add_neg, OrderedField.zero_add, h4sub1]
      _ = 1 + (-c + ofNatF 3 * x) := by
            rw [OrderedField.add_comm (ofNatF 3 * x) 1, OrderedField.add_assoc 1 (ofNatF 3 * x) (-c),
                OrderedField.add_comm (ofNatF 3 * x) (-c)]
  rw [← hfac_hi]
  exact OrderedField.mul_nonneg (sub_nonneg hhi) (sq_nonneg _)

/-- **BOUND**: `x ∈ [-1, 1] → T_3(x) ∈ [-1, 1]` via exact factorizations
    `1 - T_3(x) = (1 - x)(2x + 1)² ≥ 0` and odd symmetry `T_3(-x) = -T_3(x)`. -/
theorem chebT_three_bounds {x : F} (hlo : -1 ≤ x) (hhi : x ≤ 1) :
    -1 ≤ chebT 3 x ∧ chebT 3 x ≤ 1 := by
  constructor
  · have hneg_hi : -x ≤ 1 := by
      have h := neg_le_neg hlo; rw [neg_neg] at h; exact h
    have h_upper : chebT 3 (-x) ≤ 1 := chebT_three_le_one hneg_hi
    rw [chebT_three_odd] at h_upper
    have h := neg_le_neg h_upper
    rw [neg_neg] at h
    exact h
  · exact chebT_three_le_one hhi

/-- **BOUND**: `x ∈ [-1, 1] → T_4(x) ∈ [-1, 1]` via exact factorizations
    `1 - T_4(x) = 8x²(1 - x²) ≥ 0` and `1 + T_4(x) = 2 (2x² - 1)² ≥ 0`. -/
theorem chebT_four_bounds {x : F} (hlo : -1 ≤ x) (hhi : x ≤ 1) :
    -1 ≤ chebT 4 x ∧ chebT 4 x ≤ 1 := by
  rw [chebT_four]
  have h2pos : (0 : F) ≤ ofNatF 2 := le_of_lt (ofNatF_pos (by omega))
  have h8pos : (0 : F) ≤ ofNatF 8 := le_of_lt (ofNatF_pos (by omega))
  let u := x * x
  change -1 ≤ ofNatF 8 * (u * u) - ofNatF 8 * u + 1 ∧ ofNatF 8 * (u * u) - ofNatF 8 * u + 1 ≤ 1
  constructor
  · apply le_of_sub_nonneg
    have hfac : (ofNatF 8 * (u * u) - ofNatF 8 * u + 1) - (-1) =
        ofNatF 2 * ((ofNatF 2 * u - 1) * (ofNatF 2 * u - 1)) := by
      have hsq : (ofNatF 2 * u - 1) * (ofNatF 2 * u - 1) =
          ofNatF 4 * (u * u) - ofNatF 4 * u + 1 := by
        rw [sub_mul, mul_sub, mul_sub, mul_one, OrderedField.one_mul, mul_one]
        have h4u2 : (ofNatF 2 * u) * (ofNatF 2 * u) = ofNatF 4 * (u * u) := by
          rw [four_eq_two_mul_two]
          calc (ofNatF 2 * u) * (ofNatF 2 * u)
              = ofNatF 2 * (u * (ofNatF 2 * u)) := by rw [OrderedField.mul_assoc]
            _ = ofNatF 2 * (ofNatF 2 * (u * u)) := by
                  rw [← OrderedField.mul_assoc u (ofNatF 2) u, OrderedField.mul_comm u (ofNatF 2),
                      OrderedField.mul_assoc]
            _ = (ofNatF 2 * ofNatF 2) * (u * u) := by rw [← OrderedField.mul_assoc]
        have h4u : ofNatF 2 * u + ofNatF 2 * u = ofNatF 4 * u := by
          rw [← right_distrib, ← ofNatF_add]
        rw [h4u2, sub_def, sub_def, sub_def, sub_def, neg_add_rev, neg_neg,
            ← OrderedField.add_assoc (ofNatF 4 * (u * u) + -(ofNatF 2 * u)),
            OrderedField.add_assoc (ofNatF 4 * (u * u)) (-(ofNatF 2 * u)) (-(ofNatF 2 * u)),
            ← neg_add_rev, h4u]
      rw [hsq, OrderedField.left_distrib, mul_sub, mul_one,
          ← OrderedField.mul_assoc (ofNatF 2) (ofNatF 4) (u * u),
          ← OrderedField.mul_assoc (ofNatF 2) (ofNatF 4) u,
          ← eight_eq_two_mul_four, sub_def, neg_neg, OrderedField.add_assoc, ← two_def]
    rw [hfac]
    exact OrderedField.mul_nonneg h2pos (sq_nonneg _)
  · apply le_of_sub_nonneg
    have hfac : 1 - (ofNatF 8 * (u * u) - ofNatF 8 * u + 1) =
        ofNatF 8 * u * (1 - u) := by
      rw [mul_sub, mul_one, OrderedField.mul_assoc (ofNatF 8) u u,
          sub_def, sub_def, neg_add_rev, neg_add_rev, neg_neg,
          ← OrderedField.add_assoc, OrderedField.add_comm (1 : F),
          OrderedField.add_assoc, OrderedField.add_neg, add_zero,
          OrderedField.add_comm (-(ofNatF 8 * (u * u))) (ofNatF 8 * u), ← sub_def]
    rw [hfac]
    exact OrderedField.mul_nonneg (OrderedField.mul_nonneg h8pos (sq_nonneg x))
      (one_sub_sq_nonneg hlo hhi)

/-- **V1 BUG COUNTEREXAMPLE (Domain Explosion Theorem)**:
    For EVERY `x > 1`, `T_3(x) > x > 1`, because `T_3(x) - x = 4x(x - 1)(x + 1) > 0`.
    Any unprojected scaling augmentation or CAD coordinate outside `[-1, 1]` destabilizes Chebyshev! -/
theorem v1_chebT_three_explodes_outside_unit {x : F} (hx : 1 < x) :
    x < chebT 3 x := by
  rw [chebT_three]
  apply lt_of_sub_pos
  have hfac : (ofNatF 4 * (x * (x * x)) - ofNatF 3 * x) - x =
      ofNatF 4 * x * ((x - 1) * (x + 1)) := by
    have hxsq : (x - 1) * (x + 1) = x * x - 1 := by
      rw [sub_mul, OrderedField.one_mul, OrderedField.left_distrib, mul_one,
          sub_def, neg_add_rev, ← OrderedField.add_assoc,
          OrderedField.add_assoc (x * x) x (-x), OrderedField.add_neg, add_zero, ← sub_def]
    rw [hxsq, mul_sub, mul_one, OrderedField.mul_assoc (ofNatF 4) x (x * x)]
    have h4x : ofNatF 3 * x + x = ofNatF 4 * x := by
      rw [four_def, right_distrib, OrderedField.one_mul]
    rw [sub_def, sub_def, sub_def, OrderedField.add_assoc, ← neg_add_rev, h4x]
  rw [hfac]
  have h0x : 0 < x := lt_trans zero_lt_one hx
  have h4pos : (0 : F) < ofNatF 4 := ofNatF_pos (by omega)
  have hxm1 : 0 < x - 1 := sub_pos hx
  have hxp1 : 0 < x + 1 := by
    have h := add_lt_add h0x zero_lt_one
    rw [OrderedField.zero_add] at h; exact h
  exact mul_pos (mul_pos h4pos h0x) (mul_pos hxm1 hxp1)

/-- **V1 BUG COUNTEREXAMPLE (NoduleDataset `scale = 1.2 = 6/5`)**:
    At `x = 6/5`, `T_3(6/5) = 414/125 > 3`, violating `[-1, 1]` by >3×! -/
theorem v1_nodule_scale_1p2_exceeds_3 :
    ofNatF (F := F) 3 < chebT 3 (ofNatF 6 / ofNatF 5) := by
  rw [chebT_three]
  have h5pos : (0 : F) < ofNatF 5 := ofNatF_pos (by omega)
  have h5ne : ofNatF (F := F) 5 ≠ 0 := ne_of_gt h5pos
  have h125pos : (0 : F) < ofNatF 5 * (ofNatF 5 * ofNatF 5) :=
    mul_pos h5pos (mul_pos h5pos h5pos)
  let d := ofNatF (F := F) 5 * (ofNatF 5 * ofNatF 5)
  have hdiv_prod : ∀ x y : F, (x / ofNatF 5) * (y * ofNatF 5) = x * y := fun x y => by
    rw [OrderedField.mul_comm y (ofNatF 5), ← OrderedField.mul_assoc, div_mul_cancel h5ne]
  have hstep : ofNatF (F := F) 3 * d <
      (ofNatF 4 * ((ofNatF 6 / ofNatF 5) * ((ofNatF 6 / ofNatF 5) * (ofNatF 6 / ofNatF 5))) -
       ofNatF 3 * (ofNatF 6 / ofNatF 5)) * d := by
    have hmul_c : (ofNatF (F := F) 6 / ofNatF 5) * ((ofNatF 6 / ofNatF 5) * (ofNatF 6 / ofNatF 5)) * d =
        ofNatF 6 * (ofNatF 6 * ofNatF 6) := by
      let q := ofNatF (F := F) 6 / ofNatF 5
      have hq5 : q * ofNatF 5 = ofNatF 6 := div_mul_cancel h5ne
      change (q * (q * q)) * (ofNatF 5 * (ofNatF 5 * ofNatF 5)) = ofNatF 6 * (ofNatF 6 * ofNatF 6)
      calc (q * (q * q)) * (ofNatF 5 * (ofNatF 5 * ofNatF 5))
          = (q * ofNatF 5) * ((q * q) * (ofNatF 5 * ofNatF 5)) := by
              rw [OrderedField.mul_assoc q (q * q),
                  ← OrderedField.mul_assoc (q * q) (ofNatF 5),
                  OrderedField.mul_comm (q * q) (ofNatF 5),
                  OrderedField.mul_assoc (ofNatF 5) (q * q),
                  ← OrderedField.mul_assoc q (ofNatF 5)]
        _ = ofNatF 6 * (ofNatF 6 * ofNatF 6) := by
              rw [OrderedField.mul_assoc q q (ofNatF 5 * ofNatF 5),
                  ← OrderedField.mul_assoc q (ofNatF 5) (ofNatF 5),
                  OrderedField.mul_comm q (ofNatF 5),
                  OrderedField.mul_assoc (ofNatF 5) q (ofNatF 5),
                  ← OrderedField.mul_assoc q (ofNatF 5) (q * ofNatF 5),
                  hq5, OrderedField.mul_comm (ofNatF 5) q, hq5]
    have hmul_l : (ofNatF (F := F) 6 / ofNatF 5) * d = ofNatF 6 * (ofNatF 5 * ofNatF 5) := by
      change (ofNatF 6 / ofNatF 5) * (ofNatF 5 * (ofNatF 5 * ofNatF 5)) = _
      rw [← OrderedField.mul_assoc, div_mul_cancel h5ne]
    rw [sub_mul, OrderedField.mul_assoc (ofNatF 4), hmul_c,
        OrderedField.mul_assoc (ofNatF 3), hmul_l]
    have hnat_mul : ∀ m n : Nat, ofNatF (F := F) m * ofNatF n = ofNatF (m * n) := by
      intro m n
      induction m with
      | zero => simp [ofNatF, zero_mul]
      | succ k ih =>
        simp only [ofNatF]
        rw [right_distrib, OrderedField.one_mul, ih, ← ofNatF_add, Nat.succ_mul]
    have hlhs : ofNatF (F := F) 3 * d = ofNatF 375 := by
      change ofNatF 3 * (ofNatF 5 * (ofNatF 5 * ofNatF 5)) = ofNatF 375
      rw [hnat_mul, hnat_mul, hnat_mul]
    have hr1 : ofNatF (F := F) 4 * (ofNatF 6 * (ofNatF 6 * ofNatF 6)) = ofNatF 864 := by
      rw [hnat_mul, hnat_mul, hnat_mul]
    have hr2 : ofNatF (F := F) 3 * (ofNatF 6 * (ofNatF 5 * ofNatF 5)) = ofNatF 450 := by
      rw [hnat_mul, hnat_mul, hnat_mul]
    rw [hlhs, hr1, hr2]
    have h864 : ofNatF (F := F) 864 = ofNatF 414 + ofNatF 450 := by rw [← ofNatF_add]
    rw [h864, add_sub_cancel]
    have h414 : ofNatF (F := F) 414 = ofNatF 375 + ofNatF 39 := by rw [← ofNatF_add]
    rw [h414]
    have h39pos : (0 : F) < ofNatF 39 := ofNatF_pos (by omega)
    have h := add_lt_add_left h39pos (ofNatF (F := F) 375)
    rw [add_zero] at h; exact h
  -- Cancel d > 0
  have hdiv := div_lt_div_of_pos_right hstep h125pos
  rw [mul_div_cancel (ne_of_gt h125pos), mul_div_cancel (ne_of_gt h125pos)] at hdiv
  exact hdiv

/-- **V1 BUG COUNTEREXAMPLE (ModelNet40 `/28` CAD Normalization Bug)**:
    At `x = 10`, `T_3(10) = 3970` (catastrophic explosion!). -/
theorem v1_cad_x10_chebT_three_eq_3970 :
    chebT (F := F) 3 (ofNatF 10) = ofNatF 3970 := by
  rw [chebT_three]
  have hnat_mul : ∀ m n : Nat, ofNatF (F := F) m * ofNatF n = ofNatF (m * n) := by
    intro m n
    induction m with
    | zero => simp [ofNatF, zero_mul]
    | succ k ih =>
      simp only [ofNatF]
      rw [right_distrib, OrderedField.one_mul, ih, ← ofNatF_add, Nat.succ_mul]
  rw [hnat_mul, hnat_mul, hnat_mul, hnat_mul]
  have h4000 : ofNatF (F := F) 4000 = ofNatF 3970 + ofNatF 30 := by rw [← ofNatF_add]
  rw [h4000, add_sub_cancel]

-- ============================================================================
-- V2 IMPROVEMENT: SMOOTH STRICTLY-MONOTONE DOMAIN PROJECTION `ψ(z) = z / (1 + |z|)`
-- ============================================================================

/-- Smooth pole-free rational domain projection `ψ(z) = z / (1 + |z|)`.
    Replaces the dead-gradient `clamp(-1, 1)` bug in deep hidden layers. -/
def rationalSquash (z : F) : F :=
  z / (1 + absF z)

/-- **V2 THEOREM**: `rationalSquash z` lies strictly inside `(-1, 1)` for EVERY `z ∈ F`. -/
theorem v2_rationalSquash_strict_bounds (z : F) :
    -1 < rationalSquash z ∧ rationalSquash z < 1 := by
  rw [← absF_lt_iff]
  unfold rationalSquash
  have hden_pos : 0 < 1 + absF z := by
    have h := add_lt_add_right zero_lt_one (absF z)
    rw [OrderedField.zero_add] at h
    exact lt_of_le_of_lt (absF_nonneg z) h
  rw [absF_div (ne_of_gt hden_pos), absF_of_nonneg (le_of_lt hden_pos)]
  apply div_lt_one_of_lt _ hden_pos
  have h := add_lt_add_right zero_lt_one (absF z)
  rw [OrderedField.zero_add] at h
  exact h

/-- **V2 THEOREM (Zero Dead Gradients — Strict Monotonicity Everywhere)**:
    Unlike `clamp(-1, 1)` which is flat for `|z| ≥ 1`, `rationalSquash` is strictly
    increasing across the entire field: `a < b → rationalSquash a < rationalSquash b`. -/
theorem v2_rationalSquash_strict_mono {a b : F} (hab : a < b) :
    rationalSquash a < rationalSquash b := by
  unfold rationalSquash
  have hda : 0 < 1 + absF a := by
    have h := add_lt_add_right zero_lt_one (absF a)
    rw [OrderedField.zero_add] at h
    exact lt_of_le_of_lt (absF_nonneg a) h
  have hdb : 0 < 1 + absF b := by
    have h := add_lt_add_right zero_lt_one (absF b)
    rw [OrderedField.zero_add] at h
    exact lt_of_le_of_lt (absF_nonneg b) h
  have hprod : 0 < (1 + absF a) * (1 + absF b) := mul_pos hda hdb
  -- Show a*(1+|b|) < b*(1+|a|)
  have hnum : a * (1 + absF b) < b * (1 + absF a) := by
    apply lt_of_sub_pos
    rw [OrderedField.left_distrib, OrderedField.left_distrib, mul_one, mul_one]
    have hrearr : (b + b * absF a) - (a + a * absF b) = (b - a) + (b * absF a - a * absF b) := by
      rw [sub_def, sub_def, sub_def, neg_add_rev,
          OrderedField.add_assoc b (b * absF a) (-a + -(a * absF b)),
          ← OrderedField.add_assoc (b * absF a) (-a) (-(a * absF b)),
          OrderedField.add_comm (b * absF a) (-a),
          OrderedField.add_assoc (-a) (b * absF a) (-(a * absF b)),
          ← OrderedField.add_assoc b (-a)]
    rw [hrearr]
    have hba : 0 < b - a := sub_pos hab
    have hcross : 0 ≤ b * absF a - a * absF b := by
      by_cases ha : 0 ≤ a
      · have hb : 0 ≤ b := OrderedField.le_trans ha (le_of_lt hab)
        rw [absF_of_nonneg ha, absF_of_nonneg hb, OrderedField.mul_comm b a, sub_self]
        exact OrderedField.le_refl 0
      · have ha_lt : a < 0 := lt_of_not_le ha
        rw [absF_of_neg ha_lt]
        by_cases hb : 0 ≤ b
        · rw [absF_of_nonneg hb]
          have h1 : 0 ≤ b * (-a) := OrderedField.mul_nonneg hb (le_of_lt (neg_pos_of_neg ha_lt))
          have h2' : 0 ≤ -(a * b) := by
            rw [← neg_mul]
            exact OrderedField.mul_nonneg (le_of_lt (neg_pos_of_neg ha_lt)) hb
          have hsum := add_le_add h1 h2'
          rw [OrderedField.zero_add, ← sub_def] at hsum
          exact hsum
        · have hb_lt : b < 0 := lt_of_not_le hb
          rw [absF_of_neg hb_lt, mul_neg, mul_neg, OrderedField.mul_comm b a, sub_self]
          exact OrderedField.le_refl 0
    have htot := add_lt_add_right hba (b * absF a - a * absF b)
    rw [OrderedField.zero_add] at htot
    exact lt_of_le_of_lt hcross htot
  -- Wait: rewrite cleanly for the middle branch above!
  have h1 : (a * (1 + absF b)) / ((1 + absF a) * (1 + absF b)) <
            (b * (1 + absF a)) / ((1 + absF a) * (1 + absF b)) :=
    div_lt_div_of_pos_right hnum hprod
  have hl : (a * (1 + absF b)) / ((1 + absF a) * (1 + absF b)) = a / (1 + absF a) := by
    apply add_right_cancel (c := 0); rw [add_zero, add_zero]
    have hmul : (a * (1 + absF b)) / ((1 + absF a) * (1 + absF b)) * ((1 + absF a) * (1 + absF b)) =
                (a / (1 + absF a)) * ((1 + absF a) * (1 + absF b)) := by
      rw [div_mul_cancel (ne_of_gt hprod), ← OrderedField.mul_assoc,
          div_mul_cancel (ne_of_gt hda)]
    have hcancel := congrArg (· / ((1 + absF a) * (1 + absF b))) hmul
    rw [mul_div_cancel (ne_of_gt hprod), mul_div_cancel (ne_of_gt hprod)] at hcancel
    exact hcancel
  have hr : (b * (1 + absF a)) / ((1 + absF a) * (1 + absF b)) = b / (1 + absF b) := by
    have hmul : (b * (1 + absF a)) / ((1 + absF a) * (1 + absF b)) * ((1 + absF a) * (1 + absF b)) =
                (b / (1 + absF b)) * ((1 + absF a) * (1 + absF b)) := by
      rw [div_mul_cancel (ne_of_gt hprod), OrderedField.mul_comm (1 + absF a) (1 + absF b),
          ← OrderedField.mul_assoc, div_mul_cancel (ne_of_gt hdb)]
    have hcancel := congrArg (· / ((1 + absF a) * (1 + absF b))) hmul
    rw [mul_div_cancel (ne_of_gt hprod), mul_div_cancel (ne_of_gt hprod)] at hcancel
    exact hcancel
  rw [hl, hr] at h1
  exact h1

/-- **V2 COROLLARY (Unconditionally Bounded Deep Chebyshev Layers)**:
    For ANY unbounded deep feature `z ∈ F`, `T_1, T_2, T_3, T_4` evaluated on `rationalSquash z`
    all lie unconditionally in `[-1, 1]`. -/
theorem v2_deep_chebyshev_bounded (z : F) :
    (-1 ≤ chebT 1 (rationalSquash z) ∧ chebT 1 (rationalSquash z) ≤ 1) ∧
    (-1 ≤ chebT 2 (rationalSquash z) ∧ chebT 2 (rationalSquash z) ≤ 1) ∧
    (-1 ≤ chebT 3 (rationalSquash z) ∧ chebT 3 (rationalSquash z) ≤ 1) ∧
    (-1 ≤ chebT 4 (rationalSquash z) ∧ chebT 4 (rationalSquash z) ≤ 1) := by
  have hb := v2_rationalSquash_strict_bounds z
  have hlo := le_of_lt hb.1
  have hhi := le_of_lt hb.2
  exact ⟨⟨hlo, hhi⟩, chebT_two_bounds hlo hhi, chebT_three_bounds hlo hhi, chebT_four_bounds hlo hhi⟩

/-- **DISCRETE SYMMETRIC ORTHOGONALITY**:
    For any symmetric pair `(-x, x)`, odd-even Chebyshev products cancel identically:
    `T_1(-x) T_2(-x) + T_1(x) T_2(x) = 0` and `T_2(-x) T_3(-x) + T_2(x) T_3(x) = 0`. -/
theorem v2_cheb_symmetric_orthogonality (x : F) :
    chebT 1 (-x) * chebT 2 (-x) + chebT 1 x * chebT 2 x = 0 ∧
    chebT 2 (-x) * chebT 3 (-x) + chebT 2 x * chebT 3 x = 0 := by
  constructor
  · change (-x) * chebT 2 (-x) + x * chebT 2 x = 0
    rw [chebT_two_even, neg_mul, neg_add]
  · rw [chebT_two_even, chebT_three_odd, mul_neg, neg_add]

end FieldChebyshev

section SqrtChebyshev

variable {F : Type} [SqrtOrderedField F]

/-- Algebraic smooth squashing `σ(z) = z / √(1 + z²)`. -/
def algebraicSquash (z : F) : F :=
  z / SqrtOrderedField.sqrt (1 + z * z)

/-- **V2 THEOREM**: `algebraicSquash z ∈ (-1, 1)` for EVERY `z ∈ F`, hence `T_k(σ(z)) ∈ [-1, 1]`. -/
theorem v2_algebraicSquash_strict_bounds (z : F) :
    -1 < algebraicSquash z ∧ algebraicSquash z < 1 := by
  rw [← absF_lt_iff]
  unfold algebraicSquash
  have h1z : 0 < 1 + z * z := by
    have h := add_lt_add_right zero_lt_one (z * z)
    rw [OrderedField.zero_add] at h
    exact lt_of_le_of_lt (sq_nonneg z) h
  have hden : 0 < SqrtOrderedField.sqrt (1 + z * z) := sqrt_pos h1z
  rw [absF_div (ne_of_gt hden), absF_of_nonneg (le_of_lt hden)]
  apply div_lt_one_of_lt _ hden
  apply lt_of_sq_lt_sq (absF_nonneg z) (le_of_lt hden)
  rw [absF_sq, SqrtOrderedField.sqrt_sq (le_of_lt h1z)]
  have h := add_lt_add_right zero_lt_one (z * z)
  rw [OrderedField.zero_add] at h
  exact h

end SqrtChebyshev

end SKTPMath.Chebyshev3D
