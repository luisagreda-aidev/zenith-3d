import SKTPMath.OrderedField

/-!
# SKTPMath.RatModel

Constructive model of `OrderedField` using exact rational numbers `ℚ`
(defined as a quotient of `Int × {d : Int // 0 < d}` under cross-multiplication).
This formally certifies that `OrderedField` is **consistent (non-vacuous)**,
so every theorem proved over `[OrderedField F]` holds concretely in `ℚ ⊂ ℝ`.
-/

namespace SKTPMath.RatModel

structure PreRat where
  num : Int
  den : Int
  den_pos : 0 < den

def PreRat.equiv (a b : PreRat) : Prop :=
  a.num * b.den = b.num * a.den

theorem PreRat.equiv_refl (a : PreRat) : PreRat.equiv a a := rfl
theorem PreRat.equiv_symm {a b : PreRat} (h : PreRat.equiv a b) : PreRat.equiv b a := h.symm

theorem PreRat.equiv_trans {a b c : PreRat}
    (hab : PreRat.equiv a b) (hbc : PreRat.equiv b c) : PreRat.equiv a c := by
  unfold PreRat.equiv at *
  have hbne : b.den ≠ 0 := by have := b.den_pos; omega
  have h1 : a.num * c.den * b.den = c.num * a.den * b.den := by
    calc a.num * c.den * b.den
        = (a.num * b.den) * c.den := by rw [Int.mul_assoc, Int.mul_comm c.den b.den, ← Int.mul_assoc]
      _ = (b.num * a.den) * c.den := by rw [hab]
      _ = (b.num * c.den) * a.den := by rw [Int.mul_assoc, Int.mul_comm a.den c.den, ← Int.mul_assoc]
      _ = (c.num * b.den) * a.den := by rw [hbc]
      _ = c.num * a.den * b.den := by rw [Int.mul_assoc, Int.mul_comm b.den a.den, ← Int.mul_assoc]
  exact Int.eq_of_mul_eq_mul_right hbne h1

instance preRatSetoid : Setoid PreRat where
  r := PreRat.equiv
  iseqv := ⟨PreRat.equiv_refl, PreRat.equiv_symm, PreRat.equiv_trans⟩

/-- Constructive exact rational numbers `ℚ`. -/
def Q : Type := Quotient preRatSetoid

def Q.mk (n d : Int) (hd : 0 < d) : Q := Quotient.mk _ ⟨n, d, hd⟩
def Q.zero : Q := Q.mk 0 1 (by omega)
def Q.one : Q := Q.mk 1 1 (by omega)

def PreRat.add (a b : PreRat) : PreRat :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def PreRat.neg (a : PreRat) : PreRat :=
  ⟨-a.num, a.den, a.den_pos⟩

def PreRat.mul (a b : PreRat) : PreRat :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def PreRat.inv (a : PreRat) : PreRat :=
  if h : 0 < a.num then ⟨a.den, a.num, h⟩
  else if h2 : a.num < 0 then ⟨-a.den, -a.num, by omega⟩
  else ⟨0, 1, by omega⟩

def PreRat.le (a b : PreRat) : Prop :=
  a.num * b.den ≤ b.num * a.den

private theorem int_mul_le_mul_of_pos_right {x y k : Int} (h : x ≤ y) (hk : 0 < k) :
    x * k ≤ y * k := Int.mul_le_mul_of_nonneg_right h (by omega)

private theorem int_le_of_mul_le_mul_right {x y k : Int} (h : x * k ≤ y * k) (hk : 0 < k) :
    x ≤ y := by
  by_cases hxy : x ≤ y
  · exact hxy
  · have hlt : y < x := by omega
    have hmul : y * k < x * k := Int.mul_lt_mul_of_pos_right hlt hk
    omega

def Q.add : Q → Q → Q :=
  Quotient.lift₂ (fun a b => Quotient.mk _ (PreRat.add a b)) (by
    intro a1 b1 a2 b2 ha hb
    apply Quotient.sound
    show (a1.num * b1.den + b1.num * a1.den) * (a2.den * b2.den) =
         (a2.num * b2.den + b2.num * a2.den) * (a1.den * b1.den)
    have ha' : a1.num * a2.den = a2.num * a1.den := ha
    have hb' : b1.num * b2.den = b2.num * b1.den := hb
    rw [Int.add_mul, Int.add_mul]
    have t1 : a1.num * b1.den * (a2.den * b2.den) = a2.num * b2.den * (a1.den * b1.den) := by
      calc a1.num * b1.den * (a2.den * b2.den)
          = (a1.num * a2.den) * (b1.den * b2.den) := by grind
        _ = (a2.num * a1.den) * (b1.den * b2.den) := by rw [ha']
        _ = a2.num * b2.den * (a1.den * b1.den) := by grind
    have t2 : b1.num * a1.den * (a2.den * b2.den) = b2.num * a2.den * (a1.den * b1.den) := by
      calc b1.num * a1.den * (a2.den * b2.den)
          = (b1.num * b2.den) * (a1.den * a2.den) := by grind
        _ = (b2.num * b1.den) * (a1.den * a2.den) := by rw [hb']
        _ = b2.num * a2.den * (a1.den * b1.den) := by grind
    rw [t1, t2])

def Q.neg : Q → Q :=
  Quotient.lift (fun a => Quotient.mk _ (PreRat.neg a)) (by
    intro a b h
    apply Quotient.sound
    show (-a.num) * b.den = (-b.num) * a.den
    have h' : a.num * b.den = b.num * a.den := h
    rw [Int.neg_mul, Int.neg_mul, h'])

def Q.mul : Q → Q → Q :=
  Quotient.lift₂ (fun a b => Quotient.mk _ (PreRat.mul a b)) (by
    intro a1 b1 a2 b2 ha hb
    apply Quotient.sound
    show (a1.num * b1.num) * (a2.den * b2.den) = (a2.num * b2.num) * (a1.den * b1.den)
    have ha' : a1.num * a2.den = a2.num * a1.den := ha
    have hb' : b1.num * b2.den = b2.num * b1.den := hb
    calc (a1.num * b1.num) * (a2.den * b2.den)
        = (a1.num * a2.den) * (b1.num * b2.den) := by grind
      _ = (a2.num * a1.den) * (b2.num * b1.den) := by rw [ha', hb']
      _ = (a2.num * b2.num) * (a1.den * b1.den) := by grind)

def Q.inv : Q → Q :=
  Quotient.lift (fun a => Quotient.mk _ (PreRat.inv a)) (by
    intro a b h
    apply Quotient.sound
    have h' : a.num * b.den = b.num * a.den := h
    have ha_pos := a.den_pos
    have hb_pos := b.den_pos
    show (PreRat.inv a).num * (PreRat.inv b).den = (PreRat.inv b).num * (PreRat.inv a).den
    unfold PreRat.inv
    by_cases ha1 : 0 < a.num
    · have hb1 : 0 < b.num := by
        have hpos : 0 < b.num * a.den := by rw [← h']; exact Int.mul_pos ha1 hb_pos
        by_cases hb : 0 < b.num
        · exact hb
        · have : b.num * a.den ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (by omega)
          omega
      simp only [ha1, hb1, ↓reduceDIte]
      rw [Int.mul_comm a.den b.num, Int.mul_comm b.den a.num, h']
    · by_cases ha2 : a.num < 0
      · have hb1 : ¬ (0 < b.num) := by
          intro hb
          have h1 : 0 < b.num * a.den := Int.mul_pos hb ha_pos
          have h2 : a.num * b.den < 0 := by
            have := Int.mul_pos (show 0 < -a.num by omega) hb_pos
            rw [Int.neg_mul] at this; omega
          omega
        have hb2 : b.num < 0 := by
          by_cases h0 : b.num = 0
          · rw [h0, Int.zero_mul] at h'
            have h2 : a.num * b.den < 0 := by
              have := Int.mul_pos (show 0 < -a.num by omega) hb_pos
              rw [Int.neg_mul] at this; omega
            omega
          · omega
        simp only [ha1, ha2, hb1, hb2, ↓reduceDIte]
        rw [Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.neg_mul, Int.mul_neg, Int.neg_neg,
            Int.mul_comm a.den b.num, Int.mul_comm b.den a.num, h']
      · have ha0 : a.num = 0 := by omega
        rw [ha0, Int.zero_mul] at h'
        have hb0 : b.num = 0 := by
          by_cases hbz : b.num = 0
          · exact hbz
          · have h1 := Int.mul_eq_zero.mp h'.symm
            rcases h1 with h1 | h1
            · exact h1
            · omega
        have hb1 : ¬ (0 < b.num) := by omega
        have hb2 : ¬ (b.num < 0) := by omega
        simp only [ha1, ha2, hb1, hb2, ↓reduceDIte])

def Q.le : Q → Q → Prop :=
  Quotient.lift₂ PreRat.le (by
    intro a1 b1 a2 b2 ha hb
    apply propext
    unfold PreRat.le
    have ha' : a1.num * a2.den = a2.num * a1.den := ha
    have hb' : b1.num * b2.den = b2.num * b1.den := hb
    have hpos : 0 < a2.den * b2.den := Int.mul_pos a2.den_pos b2.den_pos
    have hpos1 : 0 < a1.den * b1.den := Int.mul_pos a1.den_pos b1.den_pos
    constructor
    · intro h
      have h1 := int_mul_le_mul_of_pos_right h hpos
      have lhs : a1.num * b1.den * (a2.den * b2.den) = (a2.num * b2.den) * (a1.den * b1.den) := by
        calc a1.num * b1.den * (a2.den * b2.den)
            = (a1.num * a2.den) * (b1.den * b2.den) := by grind
          _ = (a2.num * a1.den) * (b1.den * b2.den) := by rw [ha']
          _ = (a2.num * b2.den) * (a1.den * b1.den) := by grind
      have rhs : b1.num * a1.den * (a2.den * b2.den) = (b2.num * a2.den) * (a1.den * b1.den) := by
        calc b1.num * a1.den * (a2.den * b2.den)
            = (b1.num * b2.den) * (a1.den * a2.den) := by grind
          _ = (b2.num * b1.den) * (a1.den * a2.den) := by rw [hb']
          _ = (b2.num * a2.den) * (a1.den * b1.den) := by grind
      rw [lhs, rhs] at h1
      exact int_le_of_mul_le_mul_right h1 hpos1
    · intro h
      have h1 := int_mul_le_mul_of_pos_right h hpos1
      have lhs : a2.num * b2.den * (a1.den * b1.den) = (a1.num * b1.den) * (a2.den * b2.den) := by
        calc a2.num * b2.den * (a1.den * b1.den)
            = (a2.num * a1.den) * (b2.den * b1.den) := by grind
          _ = (a1.num * a2.den) * (b2.den * b1.den) := by rw [← ha']
          _ = (a1.num * b1.den) * (a2.den * b2.den) := by grind
      have rhs : b2.num * a2.den * (a1.den * b1.den) = (b1.num * a1.den) * (a2.den * b2.den) := by
        calc b2.num * a2.den * (a1.den * b1.den)
            = (b2.num * b1.den) * (a2.den * a1.den) := by grind
          _ = (b1.num * b2.den) * (a2.den * a1.den) := by rw [← hb']
          _ = (b1.num * a1.den) * (a2.den * b2.den) := by grind
      rw [lhs, rhs] at h1
      exact int_le_of_mul_le_mul_right h1 hpos)

def Q.lt (a b : Q) : Prop := Q.le a b ∧ ¬ Q.le b a

noncomputable instance : DecidableRel Q.le := fun _ _ => Classical.propDecidable _

noncomputable instance : SKTPMath.OrderedField Q where
  zero := Q.zero
  one := Q.one
  add := Q.add
  neg := Q.neg
  mul := Q.mul
  inv := Q.inv
  le := Q.le
  lt := Q.lt
  decLe := inferInstance
  add_assoc := fun a b c => Quotient.inductionOn₃ a b c fun x y z => by
    apply Quotient.sound
    show ((x.num * y.den + y.num * x.den) * z.den + z.num * (x.den * y.den)) * (x.den * (y.den * z.den)) =
         (x.num * (y.den * z.den) + (y.num * z.den + z.num * y.den) * x.den) * ((x.den * y.den) * z.den)
    have hmul : (x.num * y.den + y.num * x.den) * z.den + z.num * (x.den * y.den) =
                x.num * (y.den * z.den) + (y.num * z.den + z.num * y.den) * x.den := by grind
    rw [hmul, Int.mul_assoc x.den y.den z.den]
  add_comm := fun a b => Quotient.inductionOn₂ a b fun x y => by
    apply Quotient.sound
    show (x.num * y.den + y.num * x.den) * (y.den * x.den) =
         (y.num * x.den + x.num * y.den) * (x.den * y.den)
    rw [Int.add_comm (x.num * y.den), Int.mul_comm y.den x.den]
  zero_add := fun a => Quotient.inductionOn a fun x => by
    apply Quotient.sound
    show (0 * x.den + x.num * 1) * x.den = x.num * (1 * x.den)
    simp
  add_neg := fun a => Quotient.inductionOn a fun x => by
    apply Quotient.sound
    show (x.num * x.den + (-x.num) * x.den) * 1 = 0 * (x.den * x.den)
    rw [Int.neg_mul, Int.add_right_neg]; simp
  mul_assoc := fun a b c => Quotient.inductionOn₃ a b c fun x y z => by
    apply Quotient.sound
    show (x.num * y.num * z.num) * (x.den * (y.den * z.den)) =
         (x.num * (y.num * z.num)) * (x.den * y.den * z.den)
    rw [Int.mul_assoc x.num, Int.mul_assoc x.den]
  mul_comm := fun a b => Quotient.inductionOn₂ a b fun x y => by
    apply Quotient.sound
    show (x.num * y.num) * (y.den * x.den) = (y.num * x.num) * (x.den * y.den)
    rw [Int.mul_comm x.num y.num, Int.mul_comm y.den x.den]
  one_mul := fun a => Quotient.inductionOn a fun x => by
    apply Quotient.sound
    show (1 * x.num) * x.den = x.num * (1 * x.den)
    simp
  left_distrib := fun a b c => Quotient.inductionOn₃ a b c fun x y z => by
    apply Quotient.sound
    show (x.num * (y.num * z.den + z.num * y.den)) * ((x.den * y.den) * (x.den * z.den)) =
         ((x.num * y.num) * (x.den * z.den) + (x.num * z.num) * (x.den * y.den)) * (x.den * (y.den * z.den))
    rw [Int.mul_add, Int.add_mul, Int.add_mul]
    have t1 : x.num * (y.num * z.den) * (x.den * y.den * (x.den * z.den)) =
              x.num * y.num * (x.den * z.den) * (x.den * (y.den * z.den)) := by grind
    have t2 : x.num * (z.num * y.den) * (x.den * y.den * (x.den * z.den)) =
              x.num * z.num * (x.den * y.den) * (x.den * (y.den * z.den)) := by grind
    rw [t1, t2]
  zero_ne_one := by
    intro h
    have hq : (0 : Int) * 1 = 1 * 1 := Quotient.exact h
    omega
  mul_inv_cancel := fun a => Quotient.inductionOn a fun x hne => by
    have hxne : x.num ≠ 0 := by
      intro h0; apply hne; apply Quotient.sound
      show x.num * 1 = 0 * x.den; rw [h0]; simp
    apply Quotient.sound
    show (PreRat.mul x (PreRat.inv x)).num * 1 = 1 * (PreRat.mul x (PreRat.inv x)).den
    unfold PreRat.mul PreRat.inv
    by_cases hpos : 0 < x.num
    · simp only [hpos, ↓reduceDIte]; grind
    · have hneg : x.num < 0 := by omega
      simp only [hpos, hneg, ↓reduceDIte]; grind
  le_refl := fun a => Quotient.inductionOn a fun x => Int.le_refl _
  le_trans := fun {a b c} => Quotient.inductionOn₃ a b c fun x y z hxy hyz => by
    show x.num * z.den ≤ z.num * x.den
    have hxy' : x.num * y.den ≤ y.num * x.den := hxy
    have hyz' : y.num * z.den ≤ z.num * y.den := hyz
    have h1 := int_mul_le_mul_of_pos_right hxy' z.den_pos
    have h2 := int_mul_le_mul_of_pos_right hyz' x.den_pos
    have hmid : y.num * x.den * z.den = y.num * z.den * x.den := by grind
    have hcomb : x.num * y.den * z.den ≤ z.num * y.den * x.den := by
      rw [hmid] at h1; exact Int.le_trans h1 h2
    have hl : x.num * y.den * z.den = (x.num * z.den) * y.den := by grind
    have hr : z.num * y.den * x.den = (z.num * x.den) * y.den := by grind
    rw [hl, hr] at hcomb
    exact int_le_of_mul_le_mul_right hcomb y.den_pos
  le_antisymm := fun {a b} => Quotient.inductionOn₂ a b fun x y hxy hyx => by
    apply Quotient.sound
    show x.num * y.den = y.num * x.den
    exact Int.le_antisymm hxy hyx
  le_total := fun a b => Quotient.inductionOn₂ a b fun x y => Int.le_total _ _
  lt_iff_le_not_le := fun _ _ => Iff.rfl
  add_le_add_left := fun {a b} => Quotient.inductionOn₂ a b fun x y hxy c =>
    Quotient.inductionOn c fun z => by
      show (z.num * x.den + x.num * z.den) * (z.den * y.den) ≤
           (z.num * y.den + y.num * z.den) * (z.den * x.den)
      have hxy' : x.num * y.den ≤ y.num * x.den := hxy
      have hmul := int_mul_le_mul_of_pos_right hxy' (Int.mul_pos z.den_pos z.den_pos)
      grind
  mul_nonneg := fun {a b} => Quotient.inductionOn₂ a b fun x y hx hy => by
    show 0 * (x.den * y.den) ≤ (x.num * y.num) * 1
    have hx' : 0 ≤ x.num := by have : 0 * x.den ≤ x.num * 1 := hx; omega
    have hy' : 0 ≤ y.num := by have : 0 * y.den ≤ y.num * 1 := hy; omega
    have hmul : 0 ≤ x.num * y.num := Int.mul_nonneg hx' hy'
    omega

theorem orderedField_consistent : Nonempty (SKTPMath.OrderedField Q) :=
  ⟨inferInstance⟩

end SKTPMath.RatModel
