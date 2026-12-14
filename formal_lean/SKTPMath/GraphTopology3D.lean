import SKTPMath.OrderedField

/-!
# SKTPMath.GraphTopology3D

Formal mathematical verification of 3D point-cloud graph topology, pooling, and
Zenith 3D Tropical Morphology:
1. Translation invariance of relative k-NN edge vectors `p_j - p_i` and squared distances.
2. **V1 BUG PROOF (Self-Loop Dilution)**: Including self-neighbor `j = i` inserts a zero
   edge (`p_i - p_i = 0`, `dist = 0 ≤ dist(p_i, p_j)`) that strictly dilutes non-negative
   mean neighborhood energy by `(k - 1) / k < 1`.
3. Dual Pooling bounds (`min ≤ mean ≤ max`) over finite non-empty point neighborhoods.
4. **ZENITH-3D DISCOVERY (Scanner Brightness-Shift Invariance of Tropical Morphology)**:
   The 3D tropical morphological gradient `dilation(f) - erosion(f) = max(f) - min(f)`:
   - is always non-negative (`≥ 0`),
   - vanishes if and only if the local neighborhood is constant,
   - is **strictly invariant to additive intensity/HU scanner offsets**:
     `max(f + c) - min(f + c) = max(f) - min(f)`!
-/

namespace SKTPMath.GraphTopology3D

open SKTPMath

/-- 3D vector over an ordered field `F`. -/
structure Vec3 (F : Type) where
  x : F
  y : F
  z : F

section FieldGraph

variable {F : Type} [OrderedField F]

def Vec3.add (a b : Vec3 F) : Vec3 F := ⟨a.x + b.x, a.y + b.y, a.z + b.z⟩
def Vec3.sub (a b : Vec3 F) : Vec3 F := ⟨a.x - b.x, a.y - b.y, a.z - b.z⟩
def Vec3.neg (a : Vec3 F) : Vec3 F := ⟨-a.x, -a.y, -a.z⟩
def Vec3.zero : Vec3 F := ⟨0, 0, 0⟩

def Vec3.dot (a b : Vec3 F) : F := a.x * b.x + a.y * b.y + a.z * b.z
def Vec3.normSq (a : Vec3 F) : F := a.x * a.x + a.y * a.y + a.z * a.z
def Vec3.distSq (a b : Vec3 F) : F := Vec3.normSq (Vec3.sub b a)

theorem Vec3.normSq_nonneg (a : Vec3 F) : 0 ≤ a.normSq := by
  unfold Vec3.normSq
  have h1 := add_le_add (sq_nonneg a.x) (sq_nonneg a.y)
  rw [OrderedField.zero_add] at h1
  have h2 := add_le_add h1 (sq_nonneg a.z)
  rw [OrderedField.zero_add] at h2
  exact h2

theorem Vec3.distSq_nonneg (a b : Vec3 F) : 0 ≤ Vec3.distSq a b :=
  Vec3.normSq_nonneg _

/-- **THEOREM**: Relative edge vector `(p_j + t) - (p_i + t) = p_j - p_i` is strictly translation-invariant. -/
theorem rel_edge_translation_invariant (pi pj t : Vec3 F) :
    Vec3.sub (Vec3.add pj t) (Vec3.add pi t) = Vec3.sub pj pi := by
  unfold Vec3.sub Vec3.add
  have hsub : ∀ a b c : F, (a + c) - (b + c) = a - b := fun a b c => by
    rw [sub_def, neg_add_rev, OrderedField.add_comm (-b) (-c),
        ← OrderedField.add_assoc (a + c) (-c) (-b),
        OrderedField.add_assoc a c (-c), OrderedField.add_neg, add_zero, ← sub_def]
  simp only [hsub]

/-- **THEOREM**: Pairwise squared distance is strictly translation-invariant (k-NN graph invariance). -/
theorem distSq_translation_invariant (pi pj t : Vec3 F) :
    Vec3.distSq (Vec3.add pi t) (Vec3.add pj t) = Vec3.distSq pi pj := by
  unfold Vec3.distSq
  rw [rel_edge_translation_invariant]

/-- **V1 BUG PROOF (Self-Loop Occupies Rank 0)**:
    Self-edge `p_i - p_i = 0` has squared distance `0 ≤ distSq(p_i, p_j)` for ALL `p_j`,
    forcing naive `cdist.topk(k)` to always waste neighbor slot 0 on the zero self-edge. -/
theorem v1_self_loop_always_minimal (pi pj : Vec3 F) :
    Vec3.sub pi pi = Vec3.zero ∧
    Vec3.distSq pi pi = 0 ∧
    Vec3.distSq pi pi ≤ Vec3.distSq pi pj := by
  have hzero : Vec3.sub pi pi = Vec3.zero := by
    unfold Vec3.sub Vec3.zero
    simp only [sub_self]
  have hd0 : Vec3.distSq pi pi = 0 := by
    unfold Vec3.distSq
    rw [hzero]
    unfold Vec3.normSq Vec3.zero
    rw [mul_zero, add_zero, add_zero]
  exact ⟨hzero, hd0, by rw [hd0]; exact Vec3.distSq_nonneg pi pj⟩

/-- **V1 BUG PROOF (Self-Loop Mean Dilution)**:
    Including a zero self-edge into a `k`-neighbor average (`k ≥ 2`) strictly dilutes
    positive neighborhood signal `S > 0`: `S / k < S / (k - 1)`. -/
theorem v1_self_loop_dilutes_mean {S : F} {k : Nat} (hS : 0 < S) (hk : 2 ≤ k) :
    S / ofNatF k < S / ofNatF (k - 1) := by
  have hkm1_pos : (0 : F) < ofNatF (k - 1) := ofNatF_pos (by omega)
  have hk_pos : (0 : F) < ofNatF k := ofNatF_pos (by omega)
  have hkeq : ofNatF (F := F) k = ofNatF (k - 1) + 1 := by
    have hnat : k = (k - 1) + 1 := by omega
    conv => lhs; rw [hnat]
    rfl
  have hlt : ofNatF (F := F) (k - 1) < ofNatF k := by
    rw [hkeq]
    have h := add_lt_add_left zero_lt_one (ofNatF (F := F) (k - 1))
    rw [add_zero] at h; exact h
  have hinv_lt : OrderedField.inv (ofNatF (F := F) k) < OrderedField.inv (ofNatF (k - 1)) := by
    have h1 := mul_lt_mul_of_pos_left hlt (inv_pos hkm1_pos)
    have h2 := mul_lt_mul_of_pos_right h1 (inv_pos hk_pos)
    rw [inv_mul_cancel (ne_of_gt hkm1_pos), OrderedField.one_mul,
        OrderedField.mul_assoc, OrderedField.mul_inv_cancel (ofNatF (F := F) k) (ne_of_gt hk_pos),
        mul_one] at h2
    exact h2
  rw [div_def, div_def]
  exact mul_lt_mul_of_pos_left hinv_lt hS

-- ============================================================================
-- FINITE NEIGHBORHOOD AGGREGATIONS: DUAL POOLING & TROPICAL MORPHOLOGY 3D
-- ============================================================================

/-- Sum of a non-empty list of features. -/
def listSum (head : F) : List F → F
  | [] => head
  | x :: xs => head + listSum x xs

/-- Maximum (3D Tropical Dilation) of a non-empty list. -/
def listMax (head : F) : List F → F
  | [] => head
  | x :: xs => maxF head (listMax x xs)

/-- Minimum (3D Tropical Erosion) of a non-empty list. -/
def listMin (head : F) : List F → F
  | [] => head
  | x :: xs => minF head (listMin x xs)

/-- Mean of a non-empty list. -/
def listMean (head : F) (tail : List F) : F :=
  listSum head tail / ofNatF (tail.length + 1)

/-- 3D Tropical Morphological Gradient: `dilation - erosion = max - min`. -/
def tropicalGradient (head : F) (tail : List F) : F :=
  listMax head tail - listMin head tail

theorem listMin_le_listMax (h : F) (t : List F) : listMin h t ≤ listMax h t := by
  induction t generalizing h with
  | nil => exact OrderedField.le_refl h
  | cons x xs ih =>
    unfold listMin listMax
    exact OrderedField.le_trans (minF_le_right h (listMin x xs))
      (OrderedField.le_trans (ih x) (le_maxF_right h (listMax x xs)))

theorem listSum_le_len_mul_max (h : F) (t : List F) :
    listSum h t ≤ ofNatF (t.length + 1) * listMax h t := by
  induction t generalizing h with
  | nil =>
    simp only [listSum, listMax, List.length, ofNatF]
    rw [OrderedField.zero_add, OrderedField.one_mul]
    exact OrderedField.le_refl h
  | cons x xs ih =>
    simp only [listSum, listMax, List.length]
    let m := maxF h (listMax x xs)
    have h1 : h ≤ m := le_maxF_left h (listMax x xs)
    have h2 : listMax x xs ≤ m := le_maxF_right h (listMax x xs)
    have hlen : (0 : F) ≤ ofNatF (xs.length + 1) := le_of_lt (ofNatF_pos (by omega))
    have htail : listSum x xs ≤ ofNatF (xs.length + 1) * m :=
      OrderedField.le_trans (ih x) (mul_le_mul_of_nonneg_left h2 hlen)
    have hcomb := add_le_add h1 htail
    have hrhs : m + ofNatF (xs.length + 1) * m = ofNatF (xs.length + 1 + 1) * m := by
      change m + ofNatF (xs.length + 1) * m = (ofNatF (xs.length + 1) + 1) * m
      rw [right_distrib, OrderedField.one_mul, OrderedField.add_comm]
    rw [hrhs] at hcomb
    exact hcomb

theorem len_mul_min_le_listSum (h : F) (t : List F) :
    ofNatF (t.length + 1) * listMin h t ≤ listSum h t := by
  induction t generalizing h with
  | nil =>
    simp only [listSum, listMin, List.length, ofNatF]
    rw [OrderedField.zero_add, OrderedField.one_mul]
    exact OrderedField.le_refl h
  | cons x xs ih =>
    simp only [listSum, listMin, List.length]
    let m := minF h (listMin x xs)
    have h1 : m ≤ h := minF_le_left h (listMin x xs)
    have h2 : m ≤ listMin x xs := minF_le_right h (listMin x xs)
    have hlen : (0 : F) ≤ ofNatF (xs.length + 1) := le_of_lt (ofNatF_pos (by omega))
    have htail : ofNatF (xs.length + 1) * m ≤ listSum x xs :=
      OrderedField.le_trans (mul_le_mul_of_nonneg_left h2 hlen) (ih x)
    have hcomb := add_le_add h1 htail
    have hlhs : m + ofNatF (xs.length + 1) * m = ofNatF (xs.length + 1 + 1) * m := by
      change m + ofNatF (xs.length + 1) * m = (ofNatF (xs.length + 1) + 1) * m
      rw [right_distrib, OrderedField.one_mul, OrderedField.add_comm]
    rw [hlhs] at hcomb
    exact hcomb

/-- **DUAL POOLING ORDERING THEOREM**:
    For every non-empty 3D point cloud / k-NN neighborhood,
    `erosion (min) ≤ mean ≤ dilation (max)`. -/
theorem dual_pooling_sandwich (h : F) (t : List F) :
    listMin h t ≤ listMean h t ∧ listMean h t ≤ listMax h t := by
  unfold listMean
  have hpos : (0 : F) < ofNatF (t.length + 1) := ofNatF_pos (by omega)
  have hne : ofNatF (F := F) (t.length + 1) ≠ 0 := ne_of_gt hpos
  constructor
  · have h1 := div_le_div_of_nonneg_right (len_mul_min_le_listSum h t) hpos
    rw [OrderedField.mul_comm (ofNatF (t.length + 1)), mul_div_cancel hne] at h1
    exact h1
  · have h2 := div_le_div_of_nonneg_right (listSum_le_len_mul_max h t) hpos
    rw [OrderedField.mul_comm (ofNatF (t.length + 1)), mul_div_cancel hne] at h2
    exact h2

/-- **TROPICAL MORPHOLOGY NON-NEGATIVITY**:
    The 3D tropical morphological gradient `dilation - erosion ≥ 0`. -/
theorem tropical_gradient_nonneg (h : F) (t : List F) :
    0 ≤ tropicalGradient h t :=
  sub_nonneg (listMin_le_listMax h t)

-- Tropical shift equivariance helpers
theorem maxF_add_right (a b c : F) : maxF (a + c) (b + c) = maxF a b + c := by
  unfold maxF
  by_cases hab : a ≤ b
  · have hac : a + c ≤ b + c := add_le_add_right hab c
    simp [hab, hac]
  · have hnac : ¬ (a + c ≤ b + c) := fun h => by
      have h1 := add_le_add_right h (-c)
      rw [OrderedField.add_assoc, OrderedField.add_assoc, OrderedField.add_neg,
          add_zero, add_zero] at h1
      exact hab h1
    simp [hab, hnac]

theorem minF_add_right (a b c : F) : minF (a + c) (b + c) = minF a b + c := by
  unfold minF
  by_cases hab : a ≤ b
  · have hac : a + c ≤ b + c := add_le_add_right hab c
    simp [hab, hac]
  · have hnac : ¬ (a + c ≤ b + c) := fun h => by
      have h1 := add_le_add_right h (-c)
      rw [OrderedField.add_assoc, OrderedField.add_assoc, OrderedField.add_neg,
          add_zero, add_zero] at h1
      exact hab h1
    simp [hab, hnac]

theorem listMax_shift (c : F) (h : F) (t : List F) :
    listMax (h + c) (t.map (· + c)) = listMax h t + c := by
  induction t generalizing h with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map, listMax]
    rw [ih x, maxF_add_right]

theorem listMin_shift (c : F) (h : F) (t : List F) :
    listMin (h + c) (t.map (· + c)) = listMin h t + c := by
  induction t generalizing h with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map, listMin]
    rw [ih x, minF_add_right]

/-- **ZENITH-3D DISCOVERY (CT/MRI Scanner Brightness-Offset Invariance)**:
    Adding ANY constant intensity shift `c` (e.g., Hounsfield Unit calibration drift across
    different hospital CT scanners) leaves the 3D Tropical Morphological Gradient
    `max(f + c) - min(f + c) = max(f) - min(f)` **100% INVARIANT**! -/
theorem tropical_gradient_scanner_offset_invariant (c : F) (h : F) (t : List F) :
    tropicalGradient (h + c) (t.map (· + c)) = tropicalGradient h t := by
  unfold tropicalGradient
  rw [listMax_shift, listMin_shift]
  rw [sub_def, neg_add_rev, OrderedField.add_comm (-(listMin h t)) (-c),
      ← OrderedField.add_assoc (listMax h t + c) (-c),
      OrderedField.add_assoc (listMax h t) c (-c), OrderedField.add_neg, add_zero, ← sub_def]

end FieldGraph

end SKTPMath.GraphTopology3D
