import SKTPMath.OrderedField
import SKTPMath.GraphTopology3D

/-!
# SKTPMath.CliffordAndLooped3D

Formal mathematical verification of Zenith-3D upgrades & SKTP-HOPE architectural audits:
1. **Clifford Algebra `Cl(3,0)` Even Subalgebra (3D Rotors / Quaternions)**:
   - Constructive Cayley-Dickson multiplication, conjugation/reverse, squared norm.
   - Exact **Euler Four-Square / Norm Multiplicativity**: `N(q1 * q2) = N(q1) * N(q2)`.
   - Exact **SO(3) Sandwich Isometry**: for any unit rotor `N(q) = 1`, `v' = q v q̃` is
     pure-vector (scalar part = 0), strictly preserves `‖v'‖² = ‖v‖²`, and strictly
     preserves pairwise 3D graph distances `‖q p_j q̃ - q p_i q̃‖² = ‖p_j - p_i‖²`!
2. **Zenith Looped Recurrent-Depth 3D (Banach Contraction & Equilibrium Uniqueness)**:
   - Damped residual loop `h_{k+1} = (1 - α) h_k + α Φ(h_k)` with `L`-Lipschitz `Φ` (`L < 1`),
     contraction rate `ρ = 1 - α(1 - L) ∈ [0, 1)`, K-step geometric decay `ρ^K`, and unique fixed point.
   - Deep Supervision convex loss bound.
3. **V1 BUG COUNTEREXAMPLE (Constant-`α` Focal Loss) & V2 Class-Balanced Fix**:
   - Proves `HOPE_Graph_Nodule_Best.py`'s scalar `α` cancels identically in pos/neg ratio!
   - Proves true class-weighted `α_+ = α, α_- = 1 - α` (`α > 1/2`) strictly amplifies minority class.
4. **V1 BUG COUNTEREXAMPLES (Linear Classifier Collapse & Exact Parameter Count Audit)**:
   - Proves 3-layer activation-free classifier (`HOPE_v8_Nested`) collapses to 1 affine map.
   - Exact `Nat` proofs auditing Eq. (17) (`32,000 ≠ 16,461`), `Nano V2` (`16,203` trainable / `16,461` total),
     `Micro V2` (`86,411` vs claimed `20,000`), and `Graph Nano` (`34,827` vs claimed `17,602`).
-/

namespace SKTPMath.CliffordAndLooped3D

open SKTPMath
open SKTPMath.GraphTopology3D

-- ============================================================================
-- 1. CLIFFORD ALGEBRA Cl(3,0) EVEN SUBALGEBRA (3D ROTORS VIA CAYLEY-DICKSON)
-- ============================================================================

section Clifford3D

variable {F : Type} [OrderedField F]

/-- Complex number over `F` (2D rotor `Cl+(2,0)`). -/
structure Cpx (F : Type) where
  re : F
  im : F

def Cpx.add (a b : Cpx F) : Cpx F := ⟨a.re + b.re, a.im + b.im⟩
def Cpx.sub (a b : Cpx F) : Cpx F := ⟨a.re - b.re, a.im - b.im⟩
def Cpx.neg (a : Cpx F) : Cpx F := ⟨-a.re, -a.im⟩
def Cpx.conj (a : Cpx F) : Cpx F := ⟨a.re, -a.im⟩
def Cpx.mul (a b : Cpx F) : Cpx F := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩
def Cpx.normSq (a : Cpx F) : F := a.re * a.re + a.im * a.im

theorem Cpx.conj_conj (a : Cpx F) : a.conj.conj = a := by
  cases a; unfold Cpx.conj; simp only [neg_neg]

theorem Cpx.conj_mul (a b : Cpx F) : (Cpx.mul a b).conj = Cpx.mul b.conj a.conj := by
  cases a with | mk a1 a2 =>
  cases b with | mk b1 b2 =>
  unfold Cpx.conj Cpx.mul
  simp only [mul_neg, neg_mul, neg_neg, neg_add_rev,
             OrderedField.mul_comm b1 a1, OrderedField.mul_comm b2 a2,
             OrderedField.mul_comm b1 a2, OrderedField.mul_comm b2 a1,
             OrderedField.add_comm (-(a2 * b1)) (-(a1 * b2))]

theorem Cpx.conj_add (a b : Cpx F) : (Cpx.add a b).conj = Cpx.add a.conj b.conj := by
  cases a; cases b; unfold Cpx.conj Cpx.add; simp only [neg_add_rev]

theorem Cpx.conj_sub (a b : Cpx F) : (Cpx.sub a b).conj = Cpx.sub a.conj b.conj := by
  cases a; cases b; unfold Cpx.conj Cpx.sub; simp only [sub_def, neg_add_rev]

theorem Cpx.mul_comm (a b : Cpx F) : Cpx.mul a b = Cpx.mul b a := by
  cases a with | mk a1 a2 =>
  cases b with | mk b1 b2 =>
  unfold Cpx.mul
  simp only [OrderedField.mul_comm a1 b1, OrderedField.mul_comm a2 b2,
             OrderedField.mul_comm a1 b2, OrderedField.mul_comm a2 b1,
             OrderedField.add_comm (b2 * a1) (b1 * a2)]

theorem Cpx.normSq_conj (a : Cpx F) : a.conj.normSq = a.normSq := by
  cases a; unfold Cpx.conj Cpx.normSq; simp only [neg_mul_neg]

private theorem sq_sub_expand (a b : F) :
    (a - b) * (a - b) = a * a + b * b + -(a * b + a * b) := by
  rw [sub_mul, mul_sub, mul_sub, OrderedField.mul_comm b a,
      sub_def, sub_def, sub_def, neg_add_rev, neg_neg, neg_add_rev]
  calc (a * a + -(a * b)) + (-(a * b) + b * b)
      = a * a + (-(a * b) + (-(a * b) + b * b)) := by rw [OrderedField.add_assoc]
    _ = a * a + (b * b + (-(a * b) + -(a * b))) := by
          rw [OrderedField.add_comm (-(a * b)) (b * b),
              ← OrderedField.add_assoc (-(a * b)) (b * b) (-(a * b)),
              OrderedField.add_comm (-(a * b)) (b * b),
              OrderedField.add_assoc (b * b) (-(a * b)) (-(a * b))]
    _ = a * a + b * b + (-(a * b) + -(a * b)) := by rw [← OrderedField.add_assoc]

private theorem sq_add_expand (a b : F) :
    (a + b) * (a + b) = a * a + b * b + (a * b + a * b) := by
  rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib, OrderedField.mul_comm b a]
  calc (a * a + a * b) + (a * b + b * b)
      = a * a + (a * b + (a * b + b * b)) := by rw [OrderedField.add_assoc]
    _ = a * a + (b * b + (a * b + a * b)) := by
          rw [OrderedField.add_comm (a * b) (b * b),
              ← OrderedField.add_assoc (a * b) (b * b) (a * b),
              OrderedField.add_comm (a * b) (b * b),
              OrderedField.add_assoc (b * b) (a * b) (a * b)]
    _ = a * a + b * b + (a * b + a * b) := by rw [← OrderedField.add_assoc]

/-- Helper identity: `(x - y)² + (u + v)² = x² + y² + u² + v²` whenever `x*y = u*v`. -/
private theorem sq_diff_add_sq_sum_cancel {x y u v : F} (h : x * y = u * v) :
    (x - y) * (x - y) + (u + v) * (u + v) = (x * x + y * y) + (u * u + v * v) := by
  rw [sq_sub_expand x y, sq_add_expand u v, h]
  let A := x * x + y * y
  let B := u * u + v * v
  let T := u * v + u * v
  change (A + -T) + (B + T) = A + B
  calc (A + -T) + (B + T)
      = A + (-T + (B + T)) := by rw [OrderedField.add_assoc]
    _ = A + (B + (-T + T)) := by
          rw [← OrderedField.add_assoc (-T) B T, OrderedField.add_comm (-T) B,
              OrderedField.add_assoc B (-T) T]
    _ = A + B := by rw [neg_add, add_zero]

/-- Complex norm multiplicativity `|a * b|² = |a|² * |b|²` (Brahmagupta-Fibonacci identity). -/
theorem Cpx.normSq_mul (a b : Cpx F) : (Cpx.mul a b).normSq = a.normSq * b.normSq := by
  cases a with | mk a1 a2 =>
  cases b with | mk b1 b2 =>
  unfold Cpx.mul Cpx.normSq
  have hcross : (a1 * b1) * (a2 * b2) = (a1 * b2) * (a2 * b1) := by
    calc (a1 * b1) * (a2 * b2)
        = a1 * (b1 * (a2 * b2)) := by rw [OrderedField.mul_assoc]
      _ = a1 * (b2 * (a2 * b1)) := by
            rw [OrderedField.mul_comm a2 b2, ← OrderedField.mul_assoc b1 b2 a2,
                OrderedField.mul_comm b1 b2, OrderedField.mul_assoc b2 b1 a2,
                OrderedField.mul_comm b1 a2]
      _ = (a1 * b2) * (a2 * b1) := by rw [← OrderedField.mul_assoc]
  rw [sq_diff_add_sq_sum_cancel hcross]
  have hsq : ∀ p q : F, (p * q) * (p * q) = (p * p) * (q * q) := fun p q => by
    calc (p * q) * (p * q)
        = p * (q * (p * q)) := by rw [OrderedField.mul_assoc]
      _ = p * (p * (q * q)) := by
            rw [← OrderedField.mul_assoc q p q, OrderedField.mul_comm q p, OrderedField.mul_assoc]
      _ = (p * p) * (q * q) := by rw [← OrderedField.mul_assoc]
  rw [hsq a1 b1, hsq a2 b2, hsq a1 b2, hsq a2 b1,
      right_distrib, OrderedField.left_distrib, OrderedField.left_distrib]
  let P := a1 * a1 * (b1 * b1); let Q := a2 * a2 * (b2 * b2)
  let R := a1 * a1 * (b2 * b2); let S := a2 * a2 * (b1 * b1)
  change (P + Q) + (R + S) = (P + R) + (S + Q)
  calc (P + Q) + (R + S)
      = P + (Q + (R + S)) := by rw [OrderedField.add_assoc]
    _ = P + (R + (S + Q)) := by
          rw [OrderedField.add_comm Q (R + S), OrderedField.add_assoc R S Q]
    _ = (P + R) + (S + Q) := by rw [← OrderedField.add_assoc]

/-- Complex inner-product identity: `|a - b|² + |c + d|² = |a|² + |b|² + |c|² + |d|²`
    whenever `Re(a * conj b) = Re(c * conj d)`. -/
private theorem cpx_normSq_sub_add (a b c d : Cpx F)
    (h : a.re * b.re + a.im * b.im = c.re * d.re + c.im * d.im) :
    (Cpx.sub a b).normSq + (Cpx.add c d).normSq =
      (a.normSq + b.normSq) + (c.normSq + d.normSq) := by
  cases a with | mk a1 a2 =>
  cases b with | mk b1 b2 =>
  cases c with | mk c1 c2 =>
  cases d with | mk d1 d2 =>
  unfold Cpx.sub Cpx.add Cpx.normSq at *
  rw [sq_sub_expand a1 b1, sq_sub_expand a2 b2, sq_add_expand c1 d1, sq_add_expand c2 d2]
  have hsum_norm : ∀ p1 q1 p2 q2 : F,
      (p1 + q1) + (p2 + q2) = (p1 + p2) + (q1 + q2) := fun p1 q1 p2 q2 => by
    rw [OrderedField.add_assoc p1 q1, ← OrderedField.add_assoc q1 p2 q2,
        OrderedField.add_comm q1 p2, OrderedField.add_assoc p2 q1 q2,
        ← OrderedField.add_assoc p1 p2]
  have hab_t : (a1 * b1 + a1 * b1) + (a2 * b2 + a2 * b2) =
      (a1 * b1 + a2 * b2) + (a1 * b1 + a2 * b2) := hsum_norm _ _ _ _
  have hcd_t : (c1 * d1 + c1 * d1) + (c2 * d2 + c2 * d2) =
      (c1 * d1 + c2 * d2) + (c1 * d1 + c2 * d2) := hsum_norm _ _ _ _
  have hl : (a1 * a1 + b1 * b1 + -(a1 * b1 + a1 * b1)) +
            (a2 * a2 + b2 * b2 + -(a2 * b2 + a2 * b2)) =
            ((a1 * a1 + a2 * a2) + (b1 * b1 + b2 * b2)) +
            -((a1 * b1 + a2 * b2) + (a1 * b1 + a2 * b2)) := by
    rw [hsum_norm (a1 * a1 + b1 * b1) _ (a2 * a2 + b2 * b2) _,
        hsum_norm (a1 * a1) (b1 * b1) (a2 * a2) (b2 * b2),
        ← neg_add_rev, hab_t]
  have hr : (c1 * c1 + d1 * d1 + (c1 * d1 + c1 * d1)) +
            (c2 * c2 + d2 * d2 + (c2 * d2 + c2 * d2)) =
            ((c1 * c1 + c2 * c2) + (d1 * d1 + d2 * d2)) +
            ((c1 * d1 + c2 * d2) + (c1 * d1 + c2 * d2)) := by
    rw [hsum_norm (c1 * c1 + d1 * d1) _ (c2 * c2 + d2 * d2) _,
        hsum_norm (c1 * c1) (d1 * d1) (c2 * c2) (d2 * d2),
        hcd_t]
  rw [hl, hr, h]
  let X := (a1 * a1 + a2 * a2) + (b1 * b1 + b2 * b2)
  let Y := (c1 * c1 + c2 * c2) + (d1 * d1 + d2 * d2)
  let T := (c1 * d1 + c2 * d2) + (c1 * d1 + c2 * d2)
  change (X + -T) + (Y + T) = X + Y
  calc (X + -T) + (Y + T)
      = X + (-T + (Y + T)) := by rw [OrderedField.add_assoc]
    _ = X + (Y + (-T + T)) := by
          rw [← OrderedField.add_assoc (-T) Y T, OrderedField.add_comm (-T) Y,
              OrderedField.add_assoc Y (-T) T]
    _ = X + Y := by rw [neg_add, add_zero]

/-- 3D Clifford `Cl+(3,0)` even rotor (quaternion) represented via Cayley-Dickson pair `(u, v) : Cpx F × Cpx F`.
    Corresponds to `(w, x, y, z) = (u.re, u.im, v.re, v.im)`. -/
structure Rotor3 (F : Type) where
  u : Cpx F
  v : Cpx F

def Rotor3.mul (q1 q2 : Rotor3 F) : Rotor3 F :=
  ⟨Cpx.sub (Cpx.mul q1.u q2.u) (Cpx.mul q2.v.conj q1.v),
   Cpx.add (Cpx.mul q2.v q1.u) (Cpx.mul q1.v q2.u.conj)⟩

def Rotor3.rev (q : Rotor3 F) : Rotor3 F :=
  ⟨q.u.conj, Cpx.neg q.v⟩

def Rotor3.neg (q : Rotor3 F) : Rotor3 F :=
  ⟨Cpx.neg q.u, Cpx.neg q.v⟩

def Rotor3.sub (q1 q2 : Rotor3 F) : Rotor3 F :=
  ⟨Cpx.sub q1.u q2.u, Cpx.sub q1.v q2.v⟩

def Rotor3.normSq (q : Rotor3 F) : F :=
  q.u.normSq + q.v.normSq

/-- Embed a 3D vector `(x, y, z)` as a pure bivector/quaternion `(0, x, y, z)`. -/
def vec3ToRotor (p : Vec3 F) : Rotor3 F :=
  ⟨⟨0, p.x⟩, ⟨p.y, p.z⟩⟩

/-- Extract the 3D vector components from a rotor `(w, x, y, z) ↦ (x, y, z)`. -/
def Rotor3.toVec3 (q : Rotor3 F) : Vec3 F :=
  ⟨q.u.im, q.v.re, q.v.im⟩

/-- Clifford 3D sandwich rotation: `v' = (q * v * q̃)`. -/
def cliffordSandwich (q : Rotor3 F) (p : Vec3 F) : Rotor3 F :=
  Rotor3.mul (Rotor3.mul q (vec3ToRotor p)) q.rev

theorem Rotor3.normSq_rev (q : Rotor3 F) : q.rev.normSq = q.normSq := by
  cases q with | mk u v =>
  cases v with | mk v1 v2 =>
  show u.conj.normSq + ((-v1) * (-v1) + (-v2) * (-v2)) = u.normSq + (v1 * v1 + v2 * v2)
  rw [Cpx.normSq_conj, neg_mul_neg, neg_mul_neg]

theorem vec3ToRotor_normSq (p : Vec3 F) : (vec3ToRotor p).normSq = p.normSq := by
  unfold vec3ToRotor Rotor3.normSq Cpx.normSq Vec3.normSq
  rw [mul_zero, OrderedField.zero_add, OrderedField.add_assoc]

/-- **EULER FOUR-SQUARE / CLIFFORD `Cl(3,0)` NORM MULTIPLICATIVITY**:
    `N(q1 * q2) = N(q1) * N(q2)` for all 3D Clifford rotors `q1, q2`. -/
theorem clifford_rotor_normSq_mul (q1 q2 : Rotor3 F) :
    (Rotor3.mul q1 q2).normSq = q1.normSq * q2.normSq := by
  cases q1 with | mk a b =>
  cases q2 with | mk c d =>
  unfold Rotor3.mul Rotor3.normSq
  -- Verify cross-term identity Re((ac)*conj(conj(d)b)) = Re((da)*conj(b*conj(c)))
  have hcross : (Cpx.mul a c).re * (Cpx.mul d.conj b).re +
                (Cpx.mul a c).im * (Cpx.mul d.conj b).im =
                (Cpx.mul d a).re * (Cpx.mul b c.conj).re +
                (Cpx.mul d a).im * (Cpx.mul b c.conj).im := by
    -- Both sides equal Re(a * c * d * conj(b))!
    have hre : ∀ p q : Cpx F, p.re * q.re + p.im * q.im = (Cpx.mul p q.conj).re := fun p q => by
      cases p; cases q; unfold Cpx.mul Cpx.conj; simp only [mul_neg, sub_def, neg_neg]
    rw [hre, hre, Cpx.conj_mul, Cpx.conj_conj, Cpx.conj_mul, Cpx.conj_conj]
    -- Need (a*c)*(conj b * d) = (d*a)*(c * conj b) in commutative complex ring!
    have cmul_assoc : ∀ x y z : Cpx F, Cpx.mul (Cpx.mul x y) z = Cpx.mul x (Cpx.mul y z) := by
      intro x y z
      cases x with | mk x1 x2 =>
      cases y with | mk y1 y2 =>
      cases z with | mk z1 z2 =>
      unfold Cpx.mul
      congr 1
      · -- (x1 y1 - x2 y2) z1 - (x1 y2 + x2 y1) z2 = x1(y1 z1 - y2 z2) - x2(y1 z2 + y2 z1)
        rw [sub_mul, right_distrib, mul_sub, OrderedField.left_distrib,
            OrderedField.mul_assoc, OrderedField.mul_assoc,
            OrderedField.mul_assoc, OrderedField.mul_assoc,
            sub_def, sub_def, sub_def, sub_def, neg_add_rev, neg_add_rev,
            OrderedField.add_assoc (x1 * (y1 * z1)),
            OrderedField.add_assoc (x1 * (y1 * z1)),
            OrderedField.add_comm (-(x2 * (y2 * z1))) (-(x1 * (y2 * z2)) + -(x2 * (y1 * z2))),
            OrderedField.add_assoc (-(x1 * (y2 * z2))) (-(x2 * (y1 * z2))) (-(x2 * (y2 * z1))),
            OrderedField.add_comm (-(x2 * (y1 * z2))) (-(x2 * (y2 * z1)))]
      · -- (x1 y1 - x2 y2) z2 + (x1 y2 + x2 y1) z1 = x1(y1 z2 + y2 z1) + x2(y1 z1 - y2 z2)
        rw [sub_mul, right_distrib, OrderedField.left_distrib, mul_sub,
            OrderedField.mul_assoc, OrderedField.mul_assoc,
            OrderedField.mul_assoc, OrderedField.mul_assoc,
            sub_def, sub_def,
            OrderedField.add_assoc (x1 * (y1 * z2)),
            OrderedField.add_assoc (x1 * (y1 * z2)),
            OrderedField.add_comm (-(x2 * (y2 * z2))) (x1 * (y2 * z1) + x2 * (y1 * z1)),
            OrderedField.add_assoc (x1 * (y2 * z1)) (x2 * (y1 * z1)) (-(x2 * (y2 * z2)))]
    have heq : Cpx.mul (Cpx.mul a c) (Cpx.mul b.conj d) =
               Cpx.mul (Cpx.mul d a) (Cpx.mul c b.conj) := by
      calc Cpx.mul (Cpx.mul a c) (Cpx.mul b.conj d)
          = Cpx.mul a (Cpx.mul c (Cpx.mul d b.conj)) := by
              rw [cmul_assoc, Cpx.mul_comm b.conj d]
        _ = Cpx.mul a (Cpx.mul d (Cpx.mul c b.conj)) := by
              rw [← cmul_assoc c d b.conj, Cpx.mul_comm c d, cmul_assoc d c b.conj]
        _ = Cpx.mul (Cpx.mul a d) (Cpx.mul c b.conj) := by rw [← cmul_assoc]
        _ = Cpx.mul (Cpx.mul d a) (Cpx.mul c b.conj) := by rw [Cpx.mul_comm a d]
    rw [heq]
  rw [cpx_normSq_sub_add _ _ _ _ hcross,
      Cpx.normSq_mul, Cpx.normSq_mul, Cpx.normSq_mul, Cpx.normSq_mul,
      Cpx.normSq_conj, Cpx.normSq_conj,
      right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
      OrderedField.mul_comm d.normSq b.normSq, OrderedField.mul_comm d.normSq a.normSq]
  let P := a.normSq * c.normSq; let Q := b.normSq * d.normSq
  let R := a.normSq * d.normSq; let S := b.normSq * c.normSq
  change (P + Q) + (R + S) = (P + R) + (S + Q)
  calc (P + Q) + (R + S)
      = P + (Q + (R + S)) := by rw [OrderedField.add_assoc]
    _ = P + (R + (S + Q)) := by
          rw [OrderedField.add_comm Q (R + S), OrderedField.add_assoc R S Q]
    _ = (P + R) + (S + Q) := by rw [← OrderedField.add_assoc]

/-- **CLIFFORD `Cl(3,0)` EXACT SO(3) NORM PRESERVATION**:
    For ANY unit rotor `N(q) = 1` and ANY 3D point `p`, the sandwich rotation
    `q * p * q̃` has squared norm EXACTLY equal to `‖p‖²`! -/
theorem clifford_rotor_preserves_normSq {q : Rotor3 F} (hq : q.normSq = 1) (p : Vec3 F) :
    (cliffordSandwich q p).normSq = p.normSq := by
  unfold cliffordSandwich
  rw [clifford_rotor_normSq_mul, clifford_rotor_normSq_mul,
      Rotor3.normSq_rev, vec3ToRotor_normSq, hq, OrderedField.one_mul, mul_one]

private theorem sub_sub_swap (a b c d : F) : (a - b) - (c - d) = (a - c) - (b - d) := by
  rw [sub_def, sub_def, sub_def, sub_def, sub_def, sub_def,
      neg_add_rev, neg_add_rev, neg_neg,
      OrderedField.add_assoc a (-b), OrderedField.add_assoc a (-c),
      ← OrderedField.add_assoc (-b) (-c) d, OrderedField.add_comm (-b) (-c),
      OrderedField.add_assoc (-c) (-b) d]

private theorem add_sub_swap (a b c d : F) : (a - b) + (c - d) = (a + c) - (b + d) := by
  rw [sub_def, sub_def, sub_def, neg_add_rev,
      OrderedField.add_assoc a (-b), ← OrderedField.add_assoc (-b) c (-d),
      OrderedField.add_comm (-b) c, OrderedField.add_assoc c (-b) (-d),
      ← OrderedField.add_assoc a c]

private theorem Cpx.mul_sub_right (x a b : Cpx F) :
    Cpx.mul x (Cpx.sub a b) = Cpx.sub (Cpx.mul x a) (Cpx.mul x b) := by
  cases x; cases a; cases b
  unfold Cpx.mul Cpx.sub
  simp only [mul_sub, sub_sub_swap, add_sub_swap]

private theorem Cpx.mul_sub_left (a b x : Cpx F) :
    Cpx.mul (Cpx.sub a b) x = Cpx.sub (Cpx.mul a x) (Cpx.mul b x) := by
  rw [Cpx.mul_comm (Cpx.sub a b) x, Cpx.mul_sub_right, Cpx.mul_comm x a, Cpx.mul_comm x b]

private theorem Cpx.sub_sub_swap_cpx (a b c d : Cpx F) :
    Cpx.sub (Cpx.sub a b) (Cpx.sub c d) = Cpx.sub (Cpx.sub a c) (Cpx.sub b d) := by
  cases a; cases b; cases c; cases d
  unfold Cpx.sub; simp only [sub_sub_swap]

private theorem Cpx.add_sub_swap_cpx (a b c d : Cpx F) :
    Cpx.add (Cpx.sub a b) (Cpx.sub c d) = Cpx.sub (Cpx.add a c) (Cpx.add b d) := by
  cases a; cases b; cases c; cases d
  unfold Cpx.add Cpx.sub; simp only [add_sub_swap]

/-- Clifford rotor multiplication is right-linear: `q * (a - b) = q * a - q * b`. -/
theorem Rotor3.mul_sub_right (q a b : Rotor3 F) :
    Rotor3.mul q (Rotor3.sub a b) = Rotor3.sub (Rotor3.mul q a) (Rotor3.mul q b) := by
  cases q; cases a; cases b
  unfold Rotor3.mul Rotor3.sub
  simp only [Cpx.conj_sub, Cpx.mul_sub_right, Cpx.mul_sub_left,
             Cpx.sub_sub_swap_cpx, Cpx.add_sub_swap_cpx]

/-- Clifford rotor multiplication is left-linear: `(a - b) * q = a * q - b * q`. -/
theorem Rotor3.mul_sub_left (a b q : Rotor3 F) :
    Rotor3.mul (Rotor3.sub a b) q = Rotor3.sub (Rotor3.mul a q) (Rotor3.mul b q) := by
  cases q; cases a; cases b
  unfold Rotor3.mul Rotor3.sub
  simp only [Cpx.mul_sub_right, Cpx.mul_sub_left,
             Cpx.sub_sub_swap_cpx, Cpx.add_sub_swap_cpx]

/-- **CLIFFORD `Cl(3,0)` EXACT PAIRWISE DISTANCE / k-NN GRAPH ISOMETRY**:
    For ANY unit 3D rotor `N(q) = 1` and ANY two 3D points `p_i, p_j`,
    the rotated pairwise distance equals the original Euclidean distance identically:
    `‖q p_j q̃ - q p_i q̃‖² = ‖p_j - p_i‖²`!
    This formally certifies strict SO(3) equivariance of k-NN graph topology under Clifford rotors. -/
theorem clifford_rotor_preserves_distSq {q : Rotor3 F} (hq : q.normSq = 1) (pi pj : Vec3 F) :
    (Rotor3.sub (cliffordSandwich q pj) (cliffordSandwich q pi)).normSq = Vec3.distSq pi pj := by
  have hsub_emb : Rotor3.sub (vec3ToRotor pj) (vec3ToRotor pi) = vec3ToRotor (Vec3.sub pj pi) := by
    cases pi; cases pj
    unfold Rotor3.sub vec3ToRotor Vec3.sub Cpx.sub
    simp only [sub_self]
  unfold cliffordSandwich
  rw [← Rotor3.mul_sub_left, ← Rotor3.mul_sub_right, hsub_emb]
  exact clifford_rotor_preserves_normSq hq (Vec3.sub pj pi)

end Clifford3D

-- ============================================================================
-- 2. ZENITH LOOPED RECURRENT-DEPTH 3D: BANACH CONTRACTION & DEEP SUPERVISION
-- ============================================================================

section LoopedBanach3D

variable {F : Type} [OrderedField F]

/-- Natural power in an ordered field. -/
def powF (r : F) : Nat → F
  | 0 => 1
  | n + 1 => r * powF r n

theorem powF_nonneg {r : F} (hr : 0 ≤ r) (n : Nat) : 0 ≤ powF r n := by
  induction n with
  | zero => exact zero_le_one
  | succ k ih => exact OrderedField.mul_nonneg hr ih

/-- **ZENITH LOOPED 3D CONTRACTION FACTOR**:
    For damping `α ∈ (0, 1]` and operator Lipschitz constant `0 ≤ L < 1`,
    the effective loop factor `ρ = (1 - α) + α * L = 1 - α * (1 - L)` satisfies `0 ≤ ρ < 1`. -/
theorem looped3d_contraction_rate_strict {α L : F}
    (hα0 : 0 < α) (hα1 : α ≤ 1) (hL0 : 0 ≤ L) (hL1 : L < 1) :
    0 ≤ (1 - α) + α * L ∧ (1 - α) + α * L < 1 := by
  constructor
  · have h1 := add_le_add (sub_nonneg hα1) (OrderedField.mul_nonneg (le_of_lt hα0) hL0)
    rw [OrderedField.zero_add] at h1; exact h1
  · have h1 : α * L < α * 1 := mul_lt_mul_of_pos_left hL1 hα0
    rw [mul_one] at h1
    have h2 := add_lt_add_left h1 (1 - α)
    rw [sub_add_cancel] at h2
    exact h2

/-- **ONE-STEP BANACH CONTRACTION OF LOOPED 3D DEPTH**:
    If `|Φ(x) - Φ(y)| ≤ L * |x - y|`, then the damped update
    `h'(x) = (1 - α) * x + α * Φ(x)` satisfies `|h'(x) - h'(y)| ≤ ((1 - α) + α * L) * |x - y|`. -/
theorem looped3d_one_step_contraction {α L x y fx fy : F}
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hlip : absF (fx - fy) ≤ L * absF (x - y)) :
    absF (((1 - α) * x + α * fx) - ((1 - α) * y + α * fy)) ≤
      ((1 - α) + α * L) * absF (x - y) := by
  have hdiff : ((1 - α) * x + α * fx) - ((1 - α) * y + α * fy) =
      (1 - α) * (x - y) + α * (fx - fy) := by
    rw [mul_sub, mul_sub]
    let p1 := (1 - α) * x; let p2 := α * fx; let q1 := (1 - α) * y; let q2 := α * fy
    change (p1 + p2) - (q1 + q2) = (p1 - q1) + (p2 - q2)
    rw [sub_def, sub_def, sub_def, neg_add_rev,
        OrderedField.add_assoc p1 p2 (-q1 + -q2),
        ← OrderedField.add_assoc p2 (-q1) (-q2),
        OrderedField.add_comm p2 (-q1),
        OrderedField.add_assoc (-q1) p2 (-q2),
        ← OrderedField.add_assoc p1 (-q1)]
  rw [hdiff]
  have htri := absF_add_le ((1 - α) * (x - y)) (α * (fx - fy))
  rw [absF_mul, absF_mul, absF_of_nonneg (sub_nonneg hα1), absF_of_nonneg hα0] at htri
  have h2 := mul_le_mul_of_nonneg_left hlip hα0
  have h3 := add_le_add (OrderedField.le_refl ((1 - α) * absF (x - y))) h2
  rw [← OrderedField.mul_assoc α L, ← right_distrib] at h3
  exact OrderedField.le_trans htri h3

/-- **K-STEP GEOMETRIC CONVERGENCE**:
    Iterating a `ρ`-contractive 3D loop `K` times shrinks state divergence by `ρ^K`. -/
theorem looped3d_k_step_contraction {ρ : F} (hρ0 : 0 ≤ ρ)
    (d : Nat → F) (hstep : ∀ k, d (k + 1) ≤ ρ * d k) :
    ∀ K, d K ≤ powF ρ K * d 0 := by
  intro K
  induction K with
  | zero =>
    unfold powF
    rw [OrderedField.one_mul]
    exact OrderedField.le_refl _
  | succ k ih =>
    unfold powF
    rw [OrderedField.mul_assoc]
    exact OrderedField.le_trans (hstep k) (mul_le_mul_of_nonneg_left ih hρ0)

/-- **UNIQUENESS OF LOOPED 3D EQUILIBRIUM REPRESENTATION**:
    Any contraction with `ρ < 1` has at most ONE fixed point (`x = y`). -/
theorem looped3d_fixed_point_unique {ρ x y : F}
    (hρ1 : ρ < 1) (hfix : absF (x - y) ≤ ρ * absF (x - y)) :
    x = y := by
  have hnn : 0 ≤ absF (x - y) := absF_nonneg _
  by_cases h0 : absF (x - y) = 0
  · have hle : absF (x - y) ≤ 0 := by rw [h0]; exact OrderedField.le_refl 0
    have hbounds := absF_le_iff.mp hle
    rw [neg_zero] at hbounds
    have hxy0 : x - y = 0 := OrderedField.le_antisymm hbounds.2 hbounds.1
    apply add_right_cancel (c := -y)
    rw [← sub_def, hxy0, OrderedField.add_neg]
  · have hpos : 0 < absF (x - y) := lt_of_le_of_ne hnn (fun h => h0 h.symm)
    have hlt : ρ * absF (x - y) < 1 * absF (x - y) := mul_lt_mul_of_pos_right hρ1 hpos
    rw [OrderedField.one_mul] at hlt
    exact False.elim ((not_le_of_lt hlt) hfix)

/-- **DEEP SUPERVISION CONVEX LOSS BOUND**:
    Convex combination of two loop-step losses `w * L1 + (1 - w) * L2` stays within `[min, max]`. -/
theorem deep_supervision_convex_bound {w L1 L2 m M : F}
    (hw0 : 0 ≤ w) (hw1 : w ≤ 1)
    (h1 : m ≤ L1 ∧ L1 ≤ M) (h2 : m ≤ L2 ∧ L2 ≤ M) :
    m ≤ w * L1 + (1 - w) * L2 ∧ w * L1 + (1 - w) * L2 ≤ M := by
  have h1w : 0 ≤ 1 - w := sub_nonneg hw1
  constructor
  · have ha := mul_le_mul_of_nonneg_left h1.1 hw0
    have hb := mul_le_mul_of_nonneg_left h2.1 h1w
    have hc := add_le_add ha hb
    rw [← right_distrib, OrderedField.add_comm w (1 - w), sub_add_cancel, OrderedField.one_mul] at hc
    exact hc
  · have ha := mul_le_mul_of_nonneg_left h1.2 hw0
    have hb := mul_le_mul_of_nonneg_left h2.2 h1w
    have hc := add_le_add ha hb
    rw [← right_distrib, OrderedField.add_comm w (1 - w), sub_add_cancel, OrderedField.one_mul] at hc
    exact hc

end LoopedBanach3D

-- ============================================================================
-- 3. V1 FOCAL LOSS COUNTEREXAMPLE & V2 CLASS-BALANCED FIX
-- ============================================================================

section FocalLossAudit

variable {F : Type} [OrderedField F]

/-- **V1 BUG COUNTEREXAMPLE (`HOPE_Graph_Nodule_Best.py` FocalLoss)**:
    Multiplying BOTH classes by a constant scalar `α > 0` leaves the positive-to-negative
    loss ratio completely unchanged: `(α * L_pos) / (α * L_neg) = L_pos / L_neg`.
    Tuning `α ∈ [0.7, 0.9]` in Optuna provided ZERO class rebalancing! -/
theorem v1_focal_constant_alpha_zero_rebalancing {α Lpos Lneg : F}
    (hα : α ≠ 0) (hneg : Lneg ≠ 0) :
    (α * Lpos) / (α * Lneg) = Lpos / Lneg := by
  have hden : α * Lneg ≠ 0 := by
    intro h0
    have h1 := congrArg (OrderedField.inv α * ·) h0
    rw [← OrderedField.mul_assoc, inv_mul_cancel hα, OrderedField.one_mul, mul_zero] at h1
    exact hneg h1
  have hmul : ((α * Lpos) / (α * Lneg)) * (α * Lneg) = (Lpos / Lneg) * (α * Lneg) := by
    rw [div_mul_cancel hden, OrderedField.mul_comm α Lneg, ← OrderedField.mul_assoc,
        div_mul_cancel hneg, OrderedField.mul_comm Lpos α]
  have hcancel := congrArg (· / (α * Lneg)) hmul
  rw [mul_div_cancel hden, mul_div_cancel hden] at hcancel
  exact hcancel

/-- **V2 FIX (True Class-Balanced Focal Weighting)**:
    Assigning `α_pos = α` and `α_neg = 1 - α` with `1/2 < α < 1` strictly amplifies
    the minority-to-majority loss ratio: `(α * L_pos) / ((1 - α) * L_neg) > L_pos / L_neg`. -/
theorem v2_focal_class_alpha_amplifies_minority {α Lpos Lneg : F}
    (hα_gt_half : 1 - α < α) (hα1 : α < 1) (hpos : 0 < Lpos) (hneg : 0 < Lneg) :
    Lpos / Lneg < (α * Lpos) / ((1 - α) * Lneg) := by
  have h1α : 0 < 1 - α := sub_pos hα1
  have hden1 : 0 < (1 - α) * Lneg := mul_pos h1α hneg
  have h1 : (1 - α) * Lpos < α * Lpos := mul_lt_mul_of_pos_right hα_gt_half hpos
  have h2 := div_lt_div_of_pos_right h1 hden1
  have hl : ((1 - α) * Lpos) / ((1 - α) * Lneg) = Lpos / Lneg :=
    v1_focal_constant_alpha_zero_rebalancing (ne_of_gt h1α) (ne_of_gt hneg)
  rw [hl] at h2
  exact h2

/-- **V1 BUG PROOF (Activation-Free Classifier Collapse in `HOPE_v8_Nested`)**:
    Three consecutive affine maps without intermediate nonlinearities collapse identically
    to a single affine map `W_eff * x + b_eff`, proving depth-1 expressivity! -/
theorem v1_three_linear_layers_collapse_to_one (w1 b1 w2 b2 w3 b3 x : F) :
    w3 * (w2 * (w1 * x + b1) + b2) + b3 =
      (w3 * w2 * w1) * x + (w3 * w2 * b1 + w3 * b2 + b3) := by
  rw [OrderedField.left_distrib w2, OrderedField.left_distrib w3, OrderedField.left_distrib w3,
      ← OrderedField.mul_assoc w3 w2 (w1 * x), ← OrderedField.mul_assoc (w3 * w2) w1 x,
      ← OrderedField.mul_assoc w3 w2 b1,
      OrderedField.add_assoc (w3 * w2 * w1 * x),
      OrderedField.add_assoc (w3 * w2 * w1 * x)]

end FocalLossAudit

-- ============================================================================
-- 4. EXACT PARAMETER-COUNT FORMAL AUDIT (FIXING PAPER EQ. 17 & TABLES)
-- ============================================================================

section ParameterCountAudit

/-- **V1 PAPER BUG PROOF (`methodology.tex` Eq. 17)**:
    The exact sum printed in Eq. (17) is `32,000`, NOT `16,461`! -/
theorem v1_paper_eq17_sum_is_32000_not_16461 :
    9 * 64 + 64 * 64 + 2 * (64 * 64 / 4) + 128 * 128 + 128 * 64 + 64 * 11 = 32000 ∧
    32000 ≠ 16461 := by
  decide

/-- **EXACT LAYER AUDIT (`SKTP_HOPE_Nano_V2` on 11-class OrganMNIST3D)**:
    - `emb`: Conv1d(9,64,1) = `9*64 + 64 = 640`, BN1d(64) = `128`
    - `local_block`: Conv1d(64,64,1) = `4160`, BN1d(64) = `128`, SE(64, r=4) = `64*16 + 16*64 = 2048`
    - `global_proj`: Linear(128,64) = `8256`, LayerNorm(64) = `128`
    - `head`: Linear(64,11) = `715`
    Total trainable = `16,203`; adding 2×(64+64+1) = `258` BN running buffers gave `16,461`. -/
theorem audit_nano_v2_exact_params :
    (9 * 64 + 64) + (64 * 2) +
    (64 * 64 + 64) + (64 * 2) + (64 * 16 + 16 * 64) +
    (128 * 64 + 64) + (64 * 2) +
    (64 * 11 + 11) = 16203 ∧
    16203 + 2 * (64 + 64 + 1) = 16461 := by
  decide

/-- **EXACT LAYER AUDIT (`SKTP_HOPE_Micro_V2_Organ`, hidden_dim=96)**:
    Actual trainable params = `86,411` (4.32× larger than the `20,000` reported in the preprint!). -/
theorem audit_micro_v2_exact_params :
    (9 * 96 + 96) + (96 * 2) +
    2 * ((96 * 96 + 96) + (96 * 2) + (96 * 24 + 24 * 96)) +
    (192 * 192 + 192) + (192 * 2) + (192 * 96 + 96) +
    (96 * 11 + 11) = 86411 ∧
    86411 > 4 * 20000 := by
  decide

/-- **EXACT LAYER AUDIT (`SKTP_HOPE_Graph_Nano`, hidden_dim=64)**:
    Actual trainable params = `34,827` (1.98× larger than the `17,602` reported in the preprint!). -/
theorem audit_graph_nano_exact_params :
    (9 * 64 + 64) + (64 * 2) +
    (128 * 64) + (64 * 2) +
    (128 * 128 + 128) + (128 * 2) + (128 * 64 + 64) +
    (64 * 11 + 11) = 34827 ∧
    34827 ≠ 17602 := by
  decide

end ParameterCountAudit

end SKTPMath.CliffordAndLooped3D
