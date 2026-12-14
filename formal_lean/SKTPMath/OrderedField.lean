/-!
# SKTPMath.OrderedField

Self-contained algebraic foundation for ordered fields and square-root ordered fields
(strictly satisfied by ℝ, with zero custom axioms in Lean's logical kernel).
All theorems proved over `OrderedField F` or `SqrtOrderedField F` hold universally in ℝ.
-/

namespace SKTPMath

/-- An ordered field extending Lean's native arithmetic & order notations.
    Any theorem parameterized by `[OrderedField F]` holds in ℝ and ℚ. -/
class OrderedField (F : Type) extends Zero F, One F, Add F, Neg F, Mul F, LE F, LT F where
  inv : F → F
  decLe : DecidableRel (· ≤ · : F → F → Prop)
  -- Ring axioms
  add_assoc : ∀ a b c : F, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : F, a + b = b + a
  zero_add : ∀ a : F, 0 + a = a
  add_neg : ∀ a : F, a + (-a) = 0
  mul_assoc : ∀ a b c : F, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : F, a * b = b * a
  one_mul : ∀ a : F, 1 * a = a
  left_distrib : ∀ a b c : F, a * (b + c) = a * b + a * c
  zero_ne_one : (0 : F) ≠ 1
  mul_inv_cancel : ∀ a : F, a ≠ 0 → a * inv a = 1
  -- Order axioms
  le_refl : ∀ a : F, a ≤ a
  le_trans : ∀ {a b c : F}, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ {a b : F}, a ≤ b → b ≤ a → a = b
  le_total : ∀ a b : F, a ≤ b ∨ b ≤ a
  lt_iff_le_not_le : ∀ a b : F, a < b ↔ a ≤ b ∧ ¬ (b ≤ a)
  add_le_add_left : ∀ {a b : F}, a ≤ b → ∀ c : F, c + a ≤ c + b
  mul_nonneg : ∀ {a b : F}, 0 ≤ a → 0 ≤ b → 0 ≤ a * b

/-- Ordered field equipped with a square root on non-negative elements (satisfied by ℝ). -/
class SqrtOrderedField (F : Type) extends OrderedField F where
  sqrt : F → F
  sqrt_nonneg : ∀ {x : F}, 0 ≤ x → 0 ≤ sqrt x
  sqrt_sq : ∀ {x : F}, 0 ≤ x → sqrt x * sqrt x = x

section Ops

variable {F : Type} [OrderedField F]

instance : Sub F := ⟨fun a b => a + (-b)⟩
instance : Div F := ⟨fun a b => a * OrderedField.inv b⟩
instance : DecidableRel (α := F) (· ≤ ·) := OrderedField.decLe

def ofNatF : Nat → F
  | 0 => 0
  | n + 1 => ofNatF n + 1

def absF (x : F) : F :=
  if 0 ≤ x then x else -x

def minF (a b : F) : F :=
  if a ≤ b then a else b

def maxF (a b : F) : F :=
  if a ≤ b then b else a

def clampF (x lo hi : F) : F :=
  minF hi (maxF lo x)

-- Basic ring identities
theorem add_zero (a : F) : a + 0 = a := by
  rw [OrderedField.add_comm, OrderedField.zero_add]

theorem neg_add (a : F) : -a + a = 0 := by
  rw [OrderedField.add_comm, OrderedField.add_neg]

theorem mul_one (a : F) : a * 1 = a := by
  rw [OrderedField.mul_comm, OrderedField.one_mul]

theorem right_distrib (a b c : F) : (a + b) * c = a * c + b * c := by
  rw [OrderedField.mul_comm, OrderedField.left_distrib,
      OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem add_left_cancel {a b c : F} (h : c + a = c + b) : a = b := by
  have h1 : -c + (c + a) = -c + (c + b) := congrArg (-c + ·) h
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc, neg_add,
      OrderedField.zero_add, OrderedField.zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : F} (h : a + c = b + c) : a = b := by
  apply add_left_cancel (c := c)
  rw [OrderedField.add_comm c a, OrderedField.add_comm c b]
  exact h

theorem mul_zero (a : F) : a * 0 = 0 := by
  apply add_left_cancel (c := a * 0)
  have h1 : a * 0 + a * 0 = a * (0 + 0) := (OrderedField.left_distrib a 0 0).symm
  rw [OrderedField.zero_add] at h1
  rw [h1, add_zero]

theorem zero_mul (a : F) : 0 * a = 0 := by
  rw [OrderedField.mul_comm]
  exact mul_zero a

theorem neg_eq_of_add_eq_zero {a b : F} (h : a + b = 0) : b = -a := by
  apply add_left_cancel (c := a)
  rw [h, OrderedField.add_neg]

theorem neg_zero : -(0 : F) = 0 :=
  (neg_eq_of_add_eq_zero (OrderedField.zero_add 0)).symm

theorem neg_neg (a : F) : -(-a) = a :=
  (neg_eq_of_add_eq_zero (neg_add a)).symm

theorem neg_add_rev (a b : F) : -(a + b) = -a + -b := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [OrderedField.add_assoc, ← OrderedField.add_assoc b (-a) (-b),
      OrderedField.add_comm b (-a), OrderedField.add_assoc (-a) b (-b),
      OrderedField.add_neg, add_zero, OrderedField.add_neg]

theorem mul_neg (a b : F) : a * (-b) = -(a * b) := by
  apply neg_eq_of_add_eq_zero
  rw [← OrderedField.left_distrib, OrderedField.add_neg, mul_zero]

theorem neg_mul (a b : F) : (-a) * b = -(a * b) := by
  rw [OrderedField.mul_comm, mul_neg, OrderedField.mul_comm]

theorem neg_mul_neg (a b : F) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem sub_def (a b : F) : a - b = a + (-b) := rfl
theorem div_def (a b : F) : a / b = a * OrderedField.inv b := rfl
theorem sub_self (a : F) : a - a = 0 := OrderedField.add_neg a

theorem sub_zero (a : F) : a - 0 = a := by
  rw [sub_def, neg_zero, add_zero]

theorem zero_sub (a : F) : 0 - a = -a := by
  rw [sub_def, OrderedField.zero_add]

theorem sub_add_cancel (a b : F) : (a - b) + b = a := by
  rw [sub_def, OrderedField.add_assoc, neg_add, add_zero]

theorem add_sub_cancel (a b : F) : (a + b) - b = a := by
  rw [sub_def, OrderedField.add_assoc, OrderedField.add_neg, add_zero]

theorem mul_sub (a b c : F) : a * (b - c) = a * b - a * c := by
  rw [sub_def, sub_def, OrderedField.left_distrib, mul_neg]

theorem sub_mul (a b c : F) : (a - b) * c = a * c - b * c := by
  rw [sub_def, sub_def, right_distrib, neg_mul]

theorem neg_sub (a b : F) : -(a - b) = b - a := by
  rw [sub_def, sub_def, neg_add_rev, neg_neg, OrderedField.add_comm]

theorem inv_mul_cancel {a : F} (ha : a ≠ 0) : OrderedField.inv a * a = 1 := by
  rw [OrderedField.mul_comm]
  exact OrderedField.mul_inv_cancel a ha

theorem div_mul_cancel {a b : F} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [div_def, OrderedField.mul_assoc, inv_mul_cancel hb, mul_one]

theorem mul_div_cancel {a b : F} (hb : b ≠ 0) : (a * b) / b = a := by
  rw [div_def, OrderedField.mul_assoc, OrderedField.mul_inv_cancel b hb, mul_one]

theorem add_div (a b c : F) : (a + b) / c = a / c + b / c := by
  rw [div_def, div_def, div_def, right_distrib]

theorem sub_div (a b c : F) : (a - b) / c = a / c - b / c := by
  rw [div_def, div_def, div_def, sub_mul]

theorem neg_div (a b : F) : (-a) / b = -(a / b) := by
  rw [div_def, div_def, neg_mul]

theorem zero_div (a : F) : (0 : F) / a = 0 := by
  rw [div_def, zero_mul]

-- Basic order lemmas
theorem le_of_lt {a b : F} (h : a < b) : a ≤ b :=
  ((OrderedField.lt_iff_le_not_le a b).mp h).1

theorem not_le_of_lt {a b : F} (h : a < b) : ¬ (b ≤ a) :=
  ((OrderedField.lt_iff_le_not_le a b).mp h).2

theorem ne_of_lt {a b : F} (h : a < b) : a ≠ b := by
  intro heq; subst heq
  exact (not_le_of_lt h) (OrderedField.le_refl a)

theorem ne_of_gt {a b : F} (h : b < a) : a ≠ b :=
  fun heq => ne_of_lt h heq.symm

theorem lt_of_le_of_ne {a b : F} (h1 : a ≤ b) (h2 : a ≠ b) : a < b := by
  rw [OrderedField.lt_iff_le_not_le]
  refine ⟨h1, fun hba => h2 (OrderedField.le_antisymm h1 hba)⟩

theorem lt_of_not_le {a b : F} (h : ¬ (b ≤ a)) : a < b := by
  rcases OrderedField.le_total a b with hab | hba
  · exact (OrderedField.lt_iff_le_not_le a b).mpr ⟨hab, h⟩
  · exact False.elim (h hba)

theorem lt_of_le_of_lt {a b c : F} (hab : a ≤ b) (hbc : b < c) : a < c := by
  rw [OrderedField.lt_iff_le_not_le]
  exact ⟨OrderedField.le_trans hab (le_of_lt hbc),
         fun hca => not_le_of_lt hbc (OrderedField.le_trans hca hab)⟩

theorem lt_of_lt_of_le {a b c : F} (hab : a < b) (hbc : b ≤ c) : a < c := by
  rw [OrderedField.lt_iff_le_not_le]
  exact ⟨OrderedField.le_trans (le_of_lt hab) hbc,
         fun hca => not_le_of_lt hab (OrderedField.le_trans hbc hca)⟩

theorem lt_trans {a b c : F} (hab : a < b) (hbc : b < c) : a < c :=
  lt_of_lt_of_le hab (le_of_lt hbc)

theorem add_le_add_right {a b : F} (h : a ≤ b) (c : F) : a + c ≤ b + c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact OrderedField.add_le_add_left h c

theorem add_le_add {a b c d : F} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  OrderedField.le_trans (add_le_add_right h1 c) (OrderedField.add_le_add_left h2 b)

theorem add_lt_add_left {a b : F} (h : a < b) (c : F) : c + a < c + b :=
  lt_of_le_of_ne (OrderedField.add_le_add_left (le_of_lt h) c)
    (fun heq => ne_of_lt h (add_left_cancel heq))

theorem add_lt_add_right {a b : F} (h : a < b) (c : F) : a + c < b + c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact add_lt_add_left h c

theorem add_lt_add {a b c d : F} (h1 : a < b) (h2 : c < d) : a + c < b + d :=
  lt_trans (add_lt_add_right h1 c) (add_lt_add_left h2 b)

theorem neg_le_neg {a b : F} (h : a ≤ b) : -b ≤ -a := by
  have h1 := OrderedField.add_le_add_left h (-a + -b)
  have lhs : (-a + -b) + a = -b := by
    rw [OrderedField.add_comm (-a) (-b), OrderedField.add_assoc, neg_add, add_zero]
  have rhs : (-a + -b) + b = -a := by
    rw [OrderedField.add_assoc, neg_add, add_zero]
  rw [lhs, rhs] at h1
  exact h1

theorem neg_lt_neg {a b : F} (h : a < b) : -b < -a := by
  apply lt_of_le_of_ne (neg_le_neg (le_of_lt h))
  intro heq
  have h1 := congrArg (-·) heq
  rw [neg_neg, neg_neg] at h1
  exact ne_of_lt h h1.symm

theorem neg_nonneg_of_nonpos {a : F} (h : a ≤ 0) : 0 ≤ -a := by
  have h1 := neg_le_neg h; rw [neg_zero] at h1; exact h1

theorem nonpos_of_neg_nonneg {a : F} (h : 0 ≤ -a) : a ≤ 0 := by
  have h1 := neg_le_neg h; rw [neg_zero, neg_neg] at h1; exact h1

theorem neg_pos_of_neg {a : F} (h : a < 0) : 0 < -a := by
  have h1 := neg_lt_neg h; rw [neg_zero] at h1; exact h1

theorem neg_neg_of_pos {a : F} (h : 0 < a) : -a < 0 := by
  have h1 := neg_lt_neg h; rw [neg_zero] at h1; exact h1

theorem sub_nonneg {a b : F} (h : b ≤ a) : 0 ≤ a - b := by
  rw [sub_def]
  have h1 := add_le_add_right h (-b)
  rw [OrderedField.add_neg] at h1
  exact h1

theorem sub_pos {a b : F} (h : b < a) : 0 < a - b := by
  rw [sub_def]
  have h1 := add_lt_add_right h (-b)
  rw [OrderedField.add_neg] at h1
  exact h1

theorem le_of_sub_nonneg {a b : F} (h : 0 ≤ a - b) : b ≤ a := by
  rw [sub_def] at h
  have h1 := add_le_add_right h b
  rw [OrderedField.zero_add, OrderedField.add_assoc, neg_add, add_zero] at h1
  exact h1

theorem lt_of_sub_pos {a b : F} (h : 0 < a - b) : b < a := by
  rw [sub_def] at h
  have h1 := add_lt_add_right h b
  rw [OrderedField.zero_add, OrderedField.add_assoc, neg_add, add_zero] at h1
  exact h1

theorem sq_nonneg (a : F) : 0 ≤ a * a := by
  rcases OrderedField.le_total 0 a with ha | ha
  · exact OrderedField.mul_nonneg ha ha
  · have hsq := OrderedField.mul_nonneg (neg_nonneg_of_nonpos ha) (neg_nonneg_of_nonpos ha)
    rw [neg_mul_neg] at hsq
    exact hsq

theorem zero_lt_one : (0 : F) < 1 := by
  apply lt_of_le_of_ne
  · have h := sq_nonneg (1 : F); rw [mul_one] at h; exact h
  · exact OrderedField.zero_ne_one

theorem zero_le_one : (0 : F) ≤ 1 := le_of_lt zero_lt_one

theorem mul_le_mul_of_nonneg_left {a b c : F} (h : a ≤ b) (hc : 0 ≤ c) : c * a ≤ c * b := by
  apply le_of_sub_nonneg
  rw [sub_def]
  have hdiff : c * b + -(c * a) = c * (b - a) := by
    rw [sub_def, OrderedField.left_distrib, mul_neg]
  rw [hdiff]
  exact OrderedField.mul_nonneg hc (sub_nonneg h)

theorem mul_le_mul_of_nonneg_right {a b c : F} (h : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

theorem mul_pos {a b : F} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  apply lt_of_le_of_ne (OrderedField.mul_nonneg (le_of_lt ha) (le_of_lt hb))
  intro heq
  have h1 : OrderedField.inv a * (a * b) = 0 := by rw [← heq, mul_zero]
  rw [← OrderedField.mul_assoc, inv_mul_cancel (ne_of_gt ha), OrderedField.one_mul] at h1
  exact ne_of_gt hb h1

theorem mul_lt_mul_of_pos_left {a b c : F} (h : a < b) (hc : 0 < c) : c * a < c * b := by
  apply lt_of_le_of_ne (mul_le_mul_of_nonneg_left (le_of_lt h) (le_of_lt hc))
  intro heq
  have h1 := congrArg (OrderedField.inv c * ·) heq
  rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
      inv_mul_cancel (ne_of_gt hc),
      OrderedField.one_mul, OrderedField.one_mul] at h1
  exact ne_of_lt h h1

theorem mul_lt_mul_of_pos_right {a b c : F} (h : a < b) (hc : 0 < c) : a * c < b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_lt_mul_of_pos_left h hc

theorem inv_pos {a : F} (ha : 0 < a) : 0 < OrderedField.inv a := by
  rcases OrderedField.le_total 0 (OrderedField.inv a) with h | h
  · apply lt_of_le_of_ne h
    intro heq
    have hmul := OrderedField.mul_inv_cancel a (ne_of_gt ha)
    rw [← heq, mul_zero] at hmul
    exact OrderedField.zero_ne_one hmul
  · have hneg := OrderedField.mul_nonneg (le_of_lt ha) (neg_nonneg_of_nonpos h)
    rw [mul_neg] at hneg
    have hnonpos := nonpos_of_neg_nonneg hneg
    rw [OrderedField.mul_inv_cancel a (ne_of_gt ha)] at hnonpos
    exact False.elim ((not_le_of_lt zero_lt_one) hnonpos)

theorem div_pos {a b : F} (ha : 0 < a) (hb : 0 < b) : 0 < a / b :=
  mul_pos ha (inv_pos hb)

theorem div_nonneg {a b : F} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b :=
  OrderedField.mul_nonneg ha (le_of_lt (inv_pos hb))

theorem div_le_div_of_nonneg_right {a b c : F} (hab : a ≤ b) (hc : 0 < c) : a / c ≤ b / c :=
  mul_le_mul_of_nonneg_right hab (le_of_lt (inv_pos hc))

theorem div_lt_div_of_pos_right {a b c : F} (hab : a < b) (hc : 0 < c) : a / c < b / c := by
  rw [div_def, div_def, OrderedField.mul_comm a, OrderedField.mul_comm b]
  exact mul_lt_mul_of_pos_left hab (inv_pos hc)

theorem div_self {a : F} (ha : a ≠ 0) : a / a = 1 :=
  OrderedField.mul_inv_cancel a ha

theorem div_le_one_of_le {a b : F} (hab : a ≤ b) (hb : 0 < b) : a / b ≤ 1 := by
  have h := div_le_div_of_nonneg_right hab hb
  rw [div_self (ne_of_gt hb)] at h
  exact h

theorem div_lt_one_of_lt {a b : F} (hab : a < b) (hb : 0 < b) : a / b < 1 := by
  have h := div_lt_div_of_pos_right hab hb
  rw [div_self (ne_of_gt hb)] at h
  exact h

-- Absolute value lemmas
theorem absF_nonneg (x : F) : 0 ≤ absF x := by
  unfold absF; split
  · assumption
  · rename_i h; exact neg_nonneg_of_nonpos (le_of_lt (lt_of_not_le h))

theorem absF_of_nonneg {x : F} (h : 0 ≤ x) : absF x = x := by
  unfold absF; simp [h]

theorem absF_of_neg {x : F} (h : x < 0) : absF x = -x := by
  unfold absF; simp [not_le_of_lt h]

theorem le_absF (x : F) : x ≤ absF x := by
  unfold absF; split
  · exact OrderedField.le_refl x
  · rename_i h
    have hx : x ≤ 0 := le_of_lt (lt_of_not_le h)
    exact OrderedField.le_trans hx (neg_nonneg_of_nonpos hx)

theorem neg_le_absF (x : F) : -x ≤ absF x := by
  unfold absF; split
  · rename_i h
    have hnx : -x ≤ 0 := by have := neg_le_neg h; rw [neg_zero] at this; exact this
    exact OrderedField.le_trans hnx h
  · exact OrderedField.le_refl (-x)

theorem absF_le_iff {x a : F} : absF x ≤ a ↔ (-a ≤ x ∧ x ≤ a) := by
  constructor
  · intro h
    refine ⟨?_, OrderedField.le_trans (le_absF x) h⟩
    have h1 := neg_le_neg (OrderedField.le_trans (neg_le_absF x) h)
    rw [neg_neg] at h1; exact h1
  · rintro ⟨h1, h2⟩
    unfold absF; split
    · exact h2
    · have h3 := neg_le_neg h1; rw [neg_neg] at h3; exact h3

theorem absF_lt_iff {x a : F} : absF x < a ↔ (-a < x ∧ x < a) := by
  constructor
  · intro h
    refine ⟨?_, lt_of_le_of_lt (le_absF x) h⟩
    have h1 := neg_lt_neg (lt_of_le_of_lt (neg_le_absF x) h)
    rw [neg_neg] at h1; exact h1
  · rintro ⟨h1, h2⟩
    unfold absF; split
    · exact h2
    · have h3 := neg_lt_neg h1; rw [neg_neg] at h3; exact h3

theorem absF_neg (x : F) : absF (-x) = absF x := by
  apply OrderedField.le_antisymm
  · rw [absF_le_iff]; exact ⟨neg_le_neg (le_absF x), neg_le_absF x⟩
  · rw [absF_le_iff]
    refine ⟨?_, ?_⟩
    · have h := neg_le_neg (le_absF (-x)); rw [neg_neg] at h; exact h
    · have h := neg_le_absF (-x); rw [neg_neg] at h; exact h

theorem absF_sq (x : F) : absF x * absF x = x * x := by
  unfold absF; split
  · rfl
  · exact neg_mul_neg x x

theorem absF_add_le (a b : F) : absF (a + b) ≤ absF a + absF b := by
  rw [absF_le_iff]
  constructor
  · rw [neg_add_rev]
    have ha := neg_le_neg (neg_le_absF a); rw [neg_neg] at ha
    have hb := neg_le_neg (neg_le_absF b); rw [neg_neg] at hb
    exact add_le_add ha hb
  · exact add_le_add (le_absF a) (le_absF b)

theorem absF_mul (a b : F) : absF (a * b) = absF a * absF b := by
  by_cases ha : 0 ≤ a
  · by_cases hb : 0 ≤ b
    · rw [absF_of_nonneg ha, absF_of_nonneg hb, absF_of_nonneg (OrderedField.mul_nonneg ha hb)]
    · have hb_le : b ≤ 0 := le_of_lt (lt_of_not_le hb)
      have hneg : 0 ≤ -(a * b) := by
        rw [← mul_neg]; exact OrderedField.mul_nonneg ha (neg_nonneg_of_nonpos hb_le)
      have hab_le : a * b ≤ 0 := nonpos_of_neg_nonneg hneg
      rw [absF_of_nonneg ha, absF_of_neg (lt_of_not_le hb), mul_neg]
      by_cases hab : 0 ≤ a * b
      · have h0 := OrderedField.le_antisymm hab_le hab
        rw [h0, absF_of_nonneg (OrderedField.le_refl 0), neg_zero]
      · rw [absF_of_neg (lt_of_not_le hab)]
  · by_cases hb : 0 ≤ b
    · have ha_le : a ≤ 0 := le_of_lt (lt_of_not_le ha)
      have hneg : 0 ≤ -(a * b) := by
        rw [← neg_mul]; exact OrderedField.mul_nonneg (neg_nonneg_of_nonpos ha_le) hb
      have hab_le : a * b ≤ 0 := nonpos_of_neg_nonneg hneg
      rw [absF_of_neg (lt_of_not_le ha), absF_of_nonneg hb, neg_mul]
      by_cases hab : 0 ≤ a * b
      · have h0 := OrderedField.le_antisymm hab_le hab
        rw [h0, absF_of_nonneg (OrderedField.le_refl 0), neg_zero]
      · rw [absF_of_neg (lt_of_not_le hab)]
    · have ha_le : a ≤ 0 := le_of_lt (lt_of_not_le ha)
      have hb_le : b ≤ 0 := le_of_lt (lt_of_not_le hb)
      have hab : 0 ≤ a * b := by
        rw [← neg_mul_neg]
        exact OrderedField.mul_nonneg (neg_nonneg_of_nonpos ha_le) (neg_nonneg_of_nonpos hb_le)
      rw [absF_of_nonneg hab, absF_of_neg (lt_of_not_le ha), absF_of_neg (lt_of_not_le hb),
          neg_mul_neg]

theorem absF_inv {a : F} (ha : a ≠ 0) : absF (OrderedField.inv a) = OrderedField.inv (absF a) := by
  have habs_pos : 0 < absF a := by
    apply lt_of_le_of_ne (absF_nonneg a)
    intro heq
    unfold absF at heq; split at heq
    · exact ha heq.symm
    · have h0 : a = 0 := by
        have h := congrArg (-·) heq; rw [neg_zero, neg_neg] at h; exact h.symm
      exact ha h0
  have hmul : absF a * absF (OrderedField.inv a) = 1 := by
    rw [← absF_mul, OrderedField.mul_inv_cancel a ha, absF_of_nonneg zero_le_one]
  have h1 := congrArg (OrderedField.inv (absF a) * ·) hmul
  rw [mul_one, ← OrderedField.mul_assoc, inv_mul_cancel (ne_of_gt habs_pos),
      OrderedField.one_mul] at h1
  exact h1

theorem absF_div {a b : F} (hb : b ≠ 0) : absF (a / b) = absF a / absF b := by
  rw [div_def, div_def, absF_mul, absF_inv hb]

-- min / max / clamp lemmas
theorem minF_le_left (a b : F) : minF a b ≤ a := by
  unfold minF; split
  · exact OrderedField.le_refl a
  · rename_i h; exact le_of_lt (lt_of_not_le h)

theorem minF_le_right (a b : F) : minF a b ≤ b := by
  unfold minF; split
  · assumption
  · exact OrderedField.le_refl b

theorem le_minF {x a b : F} (h1 : x ≤ a) (h2 : x ≤ b) : x ≤ minF a b := by
  unfold minF; split <;> assumption

theorem le_maxF_left (a b : F) : a ≤ maxF a b := by
  unfold maxF; split
  · assumption
  · exact OrderedField.le_refl a

theorem le_maxF_right (a b : F) : b ≤ maxF a b := by
  unfold maxF; split
  · exact OrderedField.le_refl b
  · rename_i h; exact le_of_lt (lt_of_not_le h)

theorem maxF_le {x a b : F} (h1 : a ≤ x) (h2 : b ≤ x) : maxF a b ≤ x := by
  unfold maxF; split <;> assumption

theorem minF_le_maxF (a b : F) : minF a b ≤ maxF a b :=
  OrderedField.le_trans (minF_le_left a b) (le_maxF_left a b)

theorem clampF_ge_lo {x lo hi : F} (h : lo ≤ hi) : lo ≤ clampF x lo hi :=
  le_minF h (le_maxF_left lo x)

theorem clampF_le_hi (x lo hi : F) : clampF x lo hi ≤ hi :=
  minF_le_left hi (maxF lo x)

theorem clampF_bounds {x lo hi : F} (h : lo ≤ hi) : lo ≤ clampF x lo hi ∧ clampF x lo hi ≤ hi :=
  ⟨clampF_ge_lo h, clampF_le_hi x lo hi⟩

theorem le_of_sq_le_sq {a b : F} (_ha : 0 ≤ a) (hb : 0 ≤ b) (h : a * a ≤ b * b) : a ≤ b := by
  rcases OrderedField.le_total a b with hab | hba
  · exact hab
  · by_cases heq : b = a
    · rw [heq]; exact OrderedField.le_refl a
    · have hlt : b < a := lt_of_le_of_ne hba heq
      have h1 : b * b ≤ b * a := mul_le_mul_of_nonneg_left (le_of_lt hlt) hb
      have ha_pos : 0 < a := lt_of_le_of_lt hb hlt
      have h2 : b * a < a * a := by
        rw [OrderedField.mul_comm b a]
        exact mul_lt_mul_of_pos_left hlt ha_pos
      exact False.elim ((not_le_of_lt (lt_of_le_of_lt h1 h2)) h)

theorem lt_of_sq_lt_sq {a b : F} (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a * a < b * b) : a < b := by
  apply lt_of_le_of_ne (le_of_sq_le_sq ha hb (le_of_lt h))
  intro heq; subst heq
  exact ne_of_lt h rfl

theorem ofNatF_pos {n : Nat} (hn : 0 < n) : (0 : F) < ofNatF n := by
  cases n with
  | zero => contradiction
  | succ k =>
    clear hn
    induction k with
    | zero =>
      simp only [ofNatF]
      rw [OrderedField.zero_add]
      exact zero_lt_one
    | succ m ih =>
      simp only [ofNatF]
      have hstep1 : (0 : F) + 0 < ofNatF (m + 1) + 0 := add_lt_add_right ih (0 : F)
      have hstep2 : ofNatF (m + 1) + (0 : F) < ofNatF (m + 1) + (1 : F) :=
        add_lt_add_left zero_lt_one (ofNatF (m + 1))
      have h1 := lt_trans hstep1 hstep2
      rw [OrderedField.zero_add] at h1
      exact h1

theorem ofNatF_ne_zero {n : Nat} (hn : 0 < n) : ofNatF (F := F) n ≠ 0 :=
  ne_of_gt (ofNatF_pos hn)

theorem ofNatF_add (m n : Nat) : ofNatF (F := F) (m + n) = ofNatF m + ofNatF n := by
  induction n with
  | zero =>
    simp only [Nat.add_zero, ofNatF]
    rw [add_zero]
  | succ k ih =>
    rw [Nat.add_succ]
    simp only [ofNatF]
    rw [ih, OrderedField.add_assoc]

theorem ofNatF_le_of_le {m n : Nat} (h : m ≤ n) : ofNatF (F := F) m ≤ ofNatF n := by
  induction h with
  | refl => exact OrderedField.le_refl _
  | @step k _ ih =>
    simp only [ofNatF]
    have h1 := OrderedField.add_le_add_left zero_le_one (ofNatF (F := F) k)
    rw [add_zero] at h1
    exact OrderedField.le_trans ih h1

theorem inv_le_inv_of_le {a b : F} (ha : 0 < a) (hab : a ≤ b) :
    OrderedField.inv b ≤ OrderedField.inv a := by
  have hb : 0 < b := lt_of_lt_of_le ha hab
  have h1 := mul_le_mul_of_nonneg_left hab (le_of_lt (inv_pos ha))
  have h2 := mul_le_mul_of_nonneg_right h1 (le_of_lt (inv_pos hb))
  rw [inv_mul_cancel (ne_of_gt ha), OrderedField.one_mul, OrderedField.mul_assoc,
      OrderedField.mul_inv_cancel b (ne_of_gt hb), mul_one] at h2
  exact h2

theorem div_le_div_of_le_left {a b c : F} (ha : 0 ≤ a) (hb : 0 < b) (hbc : b ≤ c) :
    a / c ≤ a / b := by
  rw [div_def, div_def]
  exact mul_le_mul_of_nonneg_left (inv_le_inv_of_le hb hbc) ha

end Ops

section SqrtOps

variable {F : Type} [SqrtOrderedField F]

theorem sqrt_mono {a b : F} (ha : 0 ≤ a) (hab : a ≤ b) :
    SqrtOrderedField.sqrt a ≤ SqrtOrderedField.sqrt b := by
  have hb : 0 ≤ b := OrderedField.le_trans ha hab
  apply le_of_sq_le_sq (SqrtOrderedField.sqrt_nonneg ha) (SqrtOrderedField.sqrt_nonneg hb)
  rw [SqrtOrderedField.sqrt_sq ha, SqrtOrderedField.sqrt_sq hb]
  exact hab

theorem sqrt_strict_mono {a b : F} (ha : 0 ≤ a) (hab : a < b) :
    SqrtOrderedField.sqrt a < SqrtOrderedField.sqrt b := by
  have hb : 0 ≤ b := OrderedField.le_trans ha (le_of_lt hab)
  apply lt_of_sq_lt_sq (SqrtOrderedField.sqrt_nonneg ha) (SqrtOrderedField.sqrt_nonneg hb)
  rw [SqrtOrderedField.sqrt_sq ha, SqrtOrderedField.sqrt_sq hb]
  exact hab

theorem sqrt_pos {a : F} (ha : 0 < a) : 0 < SqrtOrderedField.sqrt a := by
  apply lt_of_le_of_ne (SqrtOrderedField.sqrt_nonneg (le_of_lt ha))
  intro heq
  have hsq := SqrtOrderedField.sqrt_sq (le_of_lt ha)
  rw [← heq, mul_zero] at hsq
  exact ne_of_gt ha hsq.symm

theorem sqrt_sq_eq_abs (x : F) : SqrtOrderedField.sqrt (x * x) = absF x := by
  have hnonneg : 0 ≤ x * x := sq_nonneg x
  have h1 : SqrtOrderedField.sqrt (x * x) ≤ absF x := by
    apply le_of_sq_le_sq (SqrtOrderedField.sqrt_nonneg hnonneg) (absF_nonneg x)
    rw [SqrtOrderedField.sqrt_sq hnonneg, absF_sq]
    exact OrderedField.le_refl (x * x)
  have h2 : absF x ≤ SqrtOrderedField.sqrt (x * x) := by
    apply le_of_sq_le_sq (absF_nonneg x) (SqrtOrderedField.sqrt_nonneg hnonneg)
    rw [SqrtOrderedField.sqrt_sq hnonneg, absF_sq]
    exact OrderedField.le_refl (x * x)
  exact OrderedField.le_antisymm h1 h2

end SqrtOps

end SKTPMath
