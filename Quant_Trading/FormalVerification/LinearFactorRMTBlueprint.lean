/-
  LinearFactorRMTBlueprint.lean
  =============================================================================
  Machine-Checked Formal Verification (Lean 4, Zero `sorry`, Zero Custom Axioms)
  of the HRT Linear Equities Factor Model, Random Matrix Theory (RMT)
  Eigenportfolio Filtering, and 2-Week Mid-Frequency Stat-Arb Invariants:

    1. HRT Note 1 Rank-Deficient Empirical Covariance Zero-Risk Trap (T < N)
       vs. Strict Positive Variance Floor of the Linear Factor Model
    2. Exact Heteroskedastic Woodbury Precision Matrix Identity, Precision-
       Weighted (GLS) Alpha Orthogonality Zero-Factor-Exposure Invariant, and
       Heteroskedastic Factor-Leakage of Naive Euclidean Orthogonality
    3. Sharpe Ratio Zero-Degree Homogeneity (HRT Note 2), Calculus-Free
       Cauchy-Schwarz Global Portfolio Optimality, Exact Parallel/Orthogonal
       Sharpe Decomposition, and the Asymptotic Parallel-Alpha Ceiling vs.
       Unbounded Orthogonal-Alpha Scaling
    4. HRT Ex-Post 4-Way PnL Attribution (Factor Tilt, Idio Tilt, Factor
       Timing, Idio Timing) & Exact Finite-Sample Timing Covariance + Drift Wedge
    5. Marchenko-Pastur RMT Bulk Geometry, 2-Week Overlapping-Horizon (T_eff < T)
       Spurious Eigenportfolio Edge Inflation, Trace-Preserving Constant-Bulk
       Clipping (Lifting Zero Modes), and the Exact Unit-Diagonal Correlation
       Normalization -> HRT Factor + Diagonal Covariance Bridge
    6. 2-Week Holding-Horizon Turnover-Penalized Quadratic Portfolio Step
       (Preserving Exact Woodbury Low-Rank + Diagonal Structure) and Exact
       H-Bar Purging Necessity & Sufficiency for Overlapping Forward Labels
    7. Active-Extension KKT Covariance-Orthogonality (`w* = w_beta + w_perp`
       with `w_beta' * Sigma_r * w_perp = 0`, Keeping RMT Factors as Soft
       Covariance Penalty) and Two-Sleeve Fractional-Kelly Log-Growth Optimality

  All theorems are proved universally over any linearly ordered field `F`
  (`[Lean.Grind.Field F] [Std.IsLinearOrder F] [Lean.Grind.OrderedRing F]`,
  covering both ℝ and ℚ), accompanied by concrete `Rat` desk witnesses proving
  non-vacuity of every hypothesis set.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

namespace LinearFactorRMTBlueprint

open Lean.Grind

/-! ### Section 0: Ordered-Field Positivity Infrastructure -/

section OrderedFieldInfra
variable {F : Type} [Field F] [LE F] [LT F] [Std.LawfulOrderLT F]
  [Std.IsLinearOrder F] [OrderedRing F] [DecidableLE F]

theorem mul_pos_of_pos {a b : F} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have h : a * 0 < a * b := OrderedRing.mul_lt_mul_of_pos_left hb ha
  have h0 : a * 0 = 0 := by grind
  rw [h0] at h
  exact h

theorem mul_nonneg_of_nonneg {a b : F} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  by_cases ha0 : a = 0
  · subst ha0; grind
  · by_cases hb0 : b = 0
    · subst hb0; grind
    · have hap : 0 < a := by grind
      have hbp : 0 < b := by grind
      have hp : 0 < a * b := mul_pos_of_pos hap hbp
      grind

theorem sq_nonneg (x : F) : 0 ≤ x * x := by
  cases Std.IsLinearPreorder.le_total 0 x with
  | inl hx =>
    exact mul_nonneg_of_nonneg hx hx
  | inr hx =>
    have hnx : 0 ≤ -x := by grind
    have hp : 0 ≤ (-x) * (-x) := mul_nonneg_of_nonneg hnx hnx
    have heq : (-x) * (-x) = x * x := by grind
    rw [heq] at hp
    exact hp

theorem sq_pos_of_ne_zero {x : F} (hx : x ≠ 0) : 0 < x * x := by
  by_cases hpos : 0 < x
  · exact mul_pos_of_pos hpos hpos
  · have hneg : 0 < -x := by grind
    have hlt : 0 < (-x) * (-x) := mul_pos_of_pos hneg hneg
    have heq : (-x) * (-x) = x * x := by grind
    rw [heq] at hlt
    exact hlt

theorem inv_pos_of_pos {a : F} (ha : 0 < a) : 0 < a⁻¹ := by
  by_cases hle : a⁻¹ ≤ 0
  · have h1 : a * a⁻¹ = 1 := by grind
    by_cases hz : a⁻¹ = 0
    · rw [hz] at h1; grind
    · have hneg : 0 < -a⁻¹ := by grind
      have hp : 0 < a * (-a⁻¹) := mul_pos_of_pos ha hneg
      have heq : a * (-a⁻¹) = -1 := by grind
      rw [heq] at hp
      have hone : (0 : F) < 1 := OrderedRing.zero_lt_one
      grind
  · grind

theorem div_pos_of_pos {a b : F} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  have hinv : 0 < b⁻¹ := inv_pos_of_pos hb
  have hp : 0 < a * b⁻¹ := mul_pos_of_pos ha hinv
  have heq : a / b = a * b⁻¹ := by grind
  rw [heq]
  exact hp

theorem div_nonneg_of_nonneg_pos {a b : F} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  have hinv : 0 < b⁻¹ := inv_pos_of_pos hb
  have hinv_nn : 0 ≤ b⁻¹ := by grind
  have hp : 0 ≤ a * b⁻¹ := mul_nonneg_of_nonneg ha hinv_nn
  have heq : a / b = a * b⁻¹ := by grind
  rw [heq]
  exact hp

theorem div_mul_cancel_of_pos {a b : F} (hb : 0 < b) : (a / b) * b = a := by
  grind

theorem mul_div_cancel_of_pos {a b : F} (hb : 0 < b) : b * (a / b) = a := by
  grind

/-! ### Theorem 1: HRT Note 1 Empirical Null-Space Zero-Risk Trap vs. Factor Model Floor -/

/-- Factor-model portfolio variance evaluated via the `O(mn + n)` exposure sketch `b = B'w`. -/
def factorPortVar3 (b1 b2 b3 sigma_f v1 v2 v3 w1 w2 w3 : F) : F :=
  let b := b1 * w1 + b2 * w2 + b3 * w3
  (b * b) * sigma_f + (v1 * (w1 * w1) + v2 * (w2 * w2) + v3 * (w3 * w3))

/--
  Theorem 1 (HRT Note 1 — Rank-Deficient Empirical Zero-Risk Trap vs. Factor Floor):
  In the high-dimensional regime `T < N` (represented by `T = 2 < N = 3`), there exist
  non-zero portfolios `w ≠ 0` orthogonal to every historical return vector (`w'r_t = 0`).
  1. The empirical sample covariance predicts **identically zero** portfolio variance `0`.
  2. The factor covariance `Sigma_r = B * Sigma_f * B' + Sigma_eps` (`Sigma_f ≥ 0`, `v_i > 0`)
     evaluates identically via the `O(mn + n)` factor sketch `b = B'w` and guarantees a
     **strictly positive** variance floor `≥ w' * Sigma_eps * w > 0`.
-/
theorem thm1_empirical_nullspace_trap_vs_factor_floor
    (r11 r12 r13 r21 r22 r23 : F)
    (b1 b2 b3 sigma_f v1 v2 v3 w1 w2 w3 : F)
    (h_orth1 : w1 * r11 + w2 * r12 + w3 * r13 = 0)
    (h_orth2 : w1 * r21 + w2 * r22 + w3 * r23 = 0)
    (hsf : 0 ≤ sigma_f)
    (hv1 : 0 < v1) (hv2 : 0 < v2) (hv3 : 0 < v3)
    (hw_nz : w1 ≠ 0 ∨ w2 ≠ 0 ∨ w3 ≠ 0) :
    let empVar := (1 / 2) * ((w1 * r11 + w2 * r12 + w3 * r13) * (w1 * r11 + w2 * r12 + w3 * r13)
                           + (w1 * r21 + w2 * r22 + w3 * r23) * (w1 * r21 + w2 * r22 + w3 * r23))
    let idioFloor := v1 * (w1 * w1) + v2 * (w2 * w2) + v3 * (w3 * w3)
    empVar = 0
    ∧ idioFloor ≤ factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 w1 w2 w3
    ∧ 0 < factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 w1 w2 w3 := by
  dsimp [factorPortVar3]
  have h_emp : (1 / 2) * ((w1 * r11 + w2 * r12 + w3 * r13) * (w1 * r11 + w2 * r12 + w3 * r13)
                        + (w1 * r21 + w2 * r22 + w3 * r23) * (w1 * r21 + w2 * r22 + w3 * r23)) = 0 := by
    grind
  have hb_sq : 0 ≤ (b1 * w1 + b2 * w2 + b3 * w3) * (b1 * w1 + b2 * w2 + b3 * w3) :=
    sq_nonneg (b1 * w1 + b2 * w2 + b3 * w3)
  have h_fac_nn : 0 ≤ ((b1 * w1 + b2 * w2 + b3 * w3) * (b1 * w1 + b2 * w2 + b3 * w3)) * sigma_f :=
    mul_nonneg_of_nonneg hb_sq hsf
  have hw1_nn : 0 ≤ v1 * (w1 * w1) := mul_nonneg_of_nonneg (by grind) (sq_nonneg w1)
  have hw2_nn : 0 ≤ v2 * (w2 * w2) := mul_nonneg_of_nonneg (by grind) (sq_nonneg w2)
  have hw3_nn : 0 ≤ v3 * (w3 * w3) := mul_nonneg_of_nonneg (by grind) (sq_nonneg w3)
  have h_idio_pos : 0 < v1 * (w1 * w1) + v2 * (w2 * w2) + v3 * (w3 * w3) := by
    cases hw_nz with
    | inl h1 =>
      have hp : 0 < v1 * (w1 * w1) := mul_pos_of_pos hv1 (sq_pos_of_ne_zero h1)
      grind
    | inr h23 =>
      cases h23 with
      | inl h2 =>
        have hp : 0 < v2 * (w2 * w2) := mul_pos_of_pos hv2 (sq_pos_of_ne_zero h2)
        grind
      | inr h3 =>
        have hp : 0 < v3 * (w3 * w3) := mul_pos_of_pos hv3 (sq_pos_of_ne_zero h3)
        grind
  refine ⟨h_emp, by grind, by grind⟩

/-! ### Theorem 2: Exact Woodbury Precision Identity & GLS vs. Euclidean Orthogonality -/

/--
  Action of the Woodbury precision matrix `Sigma_r^{-1} * x` for `N = 3`, `m = 1`
  with general heteroskedastic idiosyncratic variances `(v1, v2, v3)` (HRT Note 3):
  `Sigma_r^{-1} = Sigma_eps^{-1} - Sigma_eps^{-1} B (Sigma_f^{-1} + B' Sigma_eps^{-1} B)^{-1} B' Sigma_eps^{-1}`.
-/
def woodburySolve3 (b1 b2 b3 sigma_f v1 v2 v3 x1 x2 x3 : F) : F × F × F :=
  let h_eps := (b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3
  let cap := 1 / sigma_f + h_eps
  let proj := (b1 * x1 / v1 + b2 * x2 / v2 + b3 * x3 / v3) / cap
  (x1 / v1 - (b1 / v1) * proj,
   x2 / v2 - (b2 / v2) * proj,
   x3 / v3 - (b3 / v3) * proj)

/-- Action of `Sigma_r * y = B * Sigma_f * (B' * y) + Sigma_eps * y`. -/
def factorCovMul3 (b1 b2 b3 sigma_f v1 v2 v3 y1 y2 y3 : F) : F × F × F :=
  let by_dot := b1 * y1 + b2 * y2 + b3 * y3
  (b1 * sigma_f * by_dot + v1 * y1,
   b2 * sigma_f * by_dot + v2 * y2,
   b3 * sigma_f * by_dot + v3 * y3)

/--
  Theorem 2a (Exact Heteroskedastic Woodbury Precision Inverse):
  For every vector `x = (x1, x2, x3)`, `Sigma_r * (Sigma_r^{-1} * x) = x` holds
  identically across all coordinates whenever `sigma_f > 0` and `v1, v2, v3 > 0`.
-/
theorem thm2a_woodbury_precision_exact_inverse
    (b1 b2 b3 sigma_f v1 v2 v3 x1 x2 x3 : F)
    (hsf : 0 < sigma_f) (hv1 : 0 < v1) (hv2 : 0 < v2) (hv3 : 0 < v3) :
    let (y1, y2, y3) := woodburySolve3 b1 b2 b3 sigma_f v1 v2 v3 x1 x2 x3
    factorCovMul3 b1 b2 b3 sigma_f v1 v2 v3 y1 y2 y3 = (x1, x2, x3) := by
  dsimp [woodburySolve3, factorCovMul3]
  have h01 : (0 : F) < 1 := OrderedRing.zero_lt_one
  have h_inv_sf : 0 < 1 / sigma_f := div_pos_of_pos h01 hsf
  have ht1 : 0 ≤ (b1 * b1) / v1 := div_nonneg_of_nonneg_pos (sq_nonneg b1) hv1
  have ht2 : 0 ≤ (b2 * b2) / v2 := div_nonneg_of_nonneg_pos (sq_nonneg b2) hv2
  have ht3 : 0 ≤ (b3 * b3) / v3 := div_nonneg_of_nonneg_pos (sq_nonneg b3) hv3
  have h_cap_pos : 0 < 1 / sigma_f + ((b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3) := by
    grind
  have h_cap_ne : 1 / sigma_f + ((b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3) ≠ 0 := by
    grind
  have hsf_ne : sigma_f ≠ 0 := by grind
  have hv1_ne : v1 ≠ 0 := by grind
  have hv2_ne : v2 ≠ 0 := by grind
  have hv3_ne : v3 ≠ 0 := by grind
  ext <;> grind

/--
  Theorem 2b (GLS Precision-Weighted Orthogonality Invariant):
  When idiosyncratic expected return `mu_eps` is orthogonal to `B` in the
  precision-weighted inner product (`B' * Sigma_eps^{-1} * mu_eps = 0`):
  1. `Sigma_r^{-1} * mu_eps = Sigma_eps^{-1} * mu_eps` (factor capacitance vanishes),
  2. The optimal orthogonal-alpha portfolio `w_perp = Sigma_r^{-1} * mu_eps` has
     **identically zero factor exposure** (`B' * w_perp = 0`).
-/
theorem thm2b_gls_orthogonality_zero_factor_leak
    (b1 b2 b3 sigma_f v1 v2 v3 me1 me2 me3 : F)
    (hsf : 0 < sigma_f) (hv1 : 0 < v1) (hv2 : 0 < v2) (hv3 : 0 < v3)
    (h_gls_orth : b1 * me1 / v1 + b2 * me2 / v2 + b3 * me3 / v3 = 0) :
    let (w1, w2, w3) := woodburySolve3 b1 b2 b3 sigma_f v1 v2 v3 me1 me2 me3
    (w1, w2, w3) = (me1 / v1, me2 / v2, me3 / v3)
    ∧ b1 * w1 + b2 * w2 + b3 * w3 = 0 := by
  dsimp [woodburySolve3]
  refine ⟨?_, by grind⟩
  ext <;> grind

/-- Non-zero quotient helper (2 variables). -/
theorem div_ne_zero_of_ne_zero {x y : F} (hx : x ≠ 0) (hy : y ≠ 0) : x / y ≠ 0 := by
  grind

/-- 3-scalar Woodbury factor-exposure residual identity (isolated from asset variables). -/
theorem scalar_woodbury_leak (S He sigma_f : F)
    (hsf : sigma_f ≠ 0) (hcap : 1 / sigma_f + He ≠ 0) (hS : S ≠ 0) :
    S - He * (S / (1 / sigma_f + He)) = (S / sigma_f) / (1 / sigma_f + He)
    ∧ (S / sigma_f) / (1 / sigma_f + He) ≠ 0 := by
  refine ⟨by grind, ?_⟩
  exact div_ne_zero_of_ne_zero (div_ne_zero_of_ne_zero hS hsf) hcap

/-- Heteroskedastic Euclidean-orthogonal inner-product wedge (isolated from capacitance). -/
theorem euclid_orth_heteroskedastic_wedge (b1 b2 me1 me2 v1 v2 v3 : F)
    (hv1 : v1 ≠ 0) (hv2 : v2 ≠ 0) (hv3 : v3 ≠ 0)
    (h_orth : b1 * me1 + b2 * me2 = 0) :
    b1 * me1 / v1 + b2 * me2 / v2 + 0 * 0 / v3 = (b1 * me1 * (v2 - v1)) / (v1 * v2) := by
  grind

/--
  Theorem 2c (Naive Euclidean Orthogonality Leaks Factor Exposure Under Heteroskedasticity):
  Suppose `B' * mu_eps = b1 * me1 + b2 * me2 = 0` (Euclidean orthogonality, `b3 = 0`),
  with `b1 ≠ 0`, `me1 ≠ 0`, and heteroskedastic idiosyncratic variances `v1 ≠ v2`.
  Then the optimal portfolio `w = Sigma_r^{-1} * mu_eps` has **strictly non-zero**
  factor exposure `B' * w ≠ 0`!
-/
theorem thm2c_euclidean_orthogonality_heteroskedastic_leak
    (b1 b2 sigma_f v1 v2 v3 me1 me2 : F)
    (hsf : 0 < sigma_f) (hv1 : 0 < v1) (hv2 : 0 < v2) (hv3 : 0 < v3)
    (h_euclid_orth : b1 * me1 + b2 * me2 = 0)
    (hb1 : b1 ≠ 0) (hme1 : me1 ≠ 0) (h_het : v1 ≠ v2) :
    let (w1, w2, w3) := woodburySolve3 b1 b2 0 sigma_f v1 v2 v3 me1 me2 0
    b1 * w1 + b2 * w2 + 0 * w3 ≠ 0 := by
  dsimp [woodburySolve3]
  have h01 : (0 : F) < 1 := OrderedRing.zero_lt_one
  have h_inv_sf : 0 < 1 / sigma_f := div_pos_of_pos h01 hsf
  have ht1 : 0 ≤ (b1 * b1) / v1 := div_nonneg_of_nonneg_pos (sq_nonneg b1) hv1
  have ht2 : 0 ≤ (b2 * b2) / v2 := div_nonneg_of_nonneg_pos (sq_nonneg b2) hv2
  have hv1_ne : v1 ≠ 0 := by grind
  have hv2_ne : v2 ≠ 0 := by grind
  have hv3_ne : v3 ≠ 0 := by grind
  have hsf_ne : sigma_f ≠ 0 := by grind
  have h_cap_pos : 0 < 1 / sigma_f + (b1 * b1 / v1 + b2 * b2 / v2 + 0 * 0 / v3) := by grind
  have h_cap_ne : 1 / sigma_f + (b1 * b1 / v1 + b2 * b2 / v2 + 0 * 0 / v3) ≠ 0 := by grind
  have hS_eq := euclid_orth_heteroskedastic_wedge b1 b2 me1 me2 v1 v2 v3 hv1_ne hv2_ne hv3_ne h_euclid_orth
  have h_num_ne : b1 * me1 * (v2 - v1) ≠ 0 := by grind
  have h_den_ne : v1 * v2 ≠ 0 := by grind
  have hS_ne : (b1 * me1 / v1 + b2 * me2 / v2 + 0 * 0 / v3) ≠ 0 := by
    rw [hS_eq]
    exact div_ne_zero_of_ne_zero h_num_ne h_den_ne
  have h_lin : ∀ (P : F),
      b1 * (me1 / v1 - b1 / v1 * P) + b2 * (me2 / v2 - b2 / v2 * P) + 0 * (0 / v3 - 0 / v3 * P) =
      (b1 * me1 / v1 + b2 * me2 / v2 + 0 * 0 / v3) -
      (b1 * b1 / v1 + b2 * b2 / v2 + 0 * 0 / v3) * P := by
    intro P; grind
  rw [h_lin]
  have h_sc := scalar_woodbury_leak
    (b1 * me1 / v1 + b2 * me2 / v2 + 0 * 0 / v3)
    (b1 * b1 / v1 + b2 * b2 / v2 + 0 * 0 / v3)
    sigma_f hsf_ne h_cap_ne hS_ne
  rw [h_sc.1]
  exact h_sc.2

/-! ### Theorem 3: Sharpe Optimality, HRT Parallel/Orthogonal Decomposition & Ceiling -/

/--
  Division-free bilinear helper: whenever `(ws1, ws2, ws3)` solves `Sigma_r * ws = a`,
  1. `ws' * Sigma_r * ws = a' * ws`
  2. For any `w`, `(a' * w)^2 ≤ (a' * ws) * (w' * Sigma_r * w)`.
-/
theorem foc_implies_cauchy_schwarz3
    (b1 b2 b3 sigma_f v1 v2 v3 a1 a2 a3 ws1 ws2 ws3 w1 w2 w3 : F)
    (hsf : 0 < sigma_f) (hv1 : 0 < v1) (hv2 : 0 < v2) (hv3 : 0 < v3)
    (hfoc1 : b1 * sigma_f * (b1 * ws1 + b2 * ws2 + b3 * ws3) + v1 * ws1 = a1)
    (hfoc2 : b2 * sigma_f * (b1 * ws1 + b2 * ws2 + b3 * ws3) + v2 * ws2 = a2)
    (hfoc3 : b3 * sigma_f * (b1 * ws1 + b2 * ws2 + b3 * ws3) + v3 * ws3 = a3) :
    let A := a1 * ws1 + a2 * ws2 + a3 * ws3
    let aw := a1 * w1 + a2 * w2 + a3 * w3
    let wSw := factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 w1 w2 w3
    factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 ws1 ws2 ws3 = A
    ∧ aw * aw ≤ A * wSw := by
  dsimp [factorPortVar3]
  have h_att :
      (b1 * ws1 + b2 * ws2 + b3 * ws3) * (b1 * ws1 + b2 * ws2 + b3 * ws3) * sigma_f +
      (v1 * (ws1 * ws1) + v2 * (ws2 * ws2) + v3 * (ws3 * ws3)) =
      a1 * ws1 + a2 * ws2 + a3 * ws3 := by grind
  refine ⟨h_att, ?_⟩
  let A := a1 * ws1 + a2 * ws2 + a3 * ws3
  let C := a1 * w1 + a2 * w2 + a3 * w3
  have hf_nn : 0 ≤ (b1 * ws1 + b2 * ws2 + b3 * ws3) * (b1 * ws1 + b2 * ws2 + b3 * ws3) * sigma_f :=
    mul_nonneg_of_nonneg (sq_nonneg _) (by grind)
  have h1_nn : 0 ≤ v1 * (ws1 * ws1) := mul_nonneg_of_nonneg (by grind) (sq_nonneg ws1)
  have h2_nn : 0 ≤ v2 * (ws2 * ws2) := mul_nonneg_of_nonneg (by grind) (sq_nonneg ws2)
  have h3_nn : 0 ≤ v3 * (ws3 * ws3) := mul_nonneg_of_nonneg (by grind) (sq_nonneg ws3)
  have hA_nn : 0 ≤ A := by dsimp [A]; grind
  by_cases hA0 : A = 0
  · have hz1 : ws1 = 0 := by
      by_cases hne : ws1 = 0
      · exact hne
      · have hp : 0 < v1 * (ws1 * ws1) := mul_pos_of_pos hv1 (sq_pos_of_ne_zero hne)
        dsimp [A] at hA0; grind
    have hz2 : ws2 = 0 := by
      by_cases hne : ws2 = 0
      · exact hne
      · have hp : 0 < v2 * (ws2 * ws2) := mul_pos_of_pos hv2 (sq_pos_of_ne_zero hne)
        dsimp [A] at hA0; grind
    have hz3 : ws3 = 0 := by
      by_cases hne : ws3 = 0
      · exact hne
      · have hp : 0 < v3 * (ws3 * ws3) := mul_pos_of_pos hv3 (sq_pos_of_ne_zero hne)
        dsimp [A] at hA0; grind
    have ha0 : a1 = 0 ∧ a2 = 0 ∧ a3 = 0 := by grind
    grind
  · have hA_pos : 0 < A := by grind
    let u1 := A * w1 - C * ws1
    let u2 := A * w2 - C * ws2
    let u3 := A * w3 - C * ws3
    have hu_nn :
        0 ≤ (b1 * u1 + b2 * u2 + b3 * u3) * (b1 * u1 + b2 * u2 + b3 * u3) * sigma_f +
            (v1 * (u1 * u1) + v2 * (u2 * u2) + v3 * (u3 * u3)) := by
      have hfu : 0 ≤ (b1 * u1 + b2 * u2 + b3 * u3) * (b1 * u1 + b2 * u2 + b3 * u3) * sigma_f :=
        mul_nonneg_of_nonneg (sq_nonneg _) (by grind)
      have hu1 : 0 ≤ v1 * (u1 * u1) := mul_nonneg_of_nonneg (by grind) (sq_nonneg u1)
      have hu2 : 0 ≤ v2 * (u2 * u2) := mul_nonneg_of_nonneg (by grind) (sq_nonneg u2)
      have hu3 : 0 ≤ v3 * (u3 * u3) := mul_nonneg_of_nonneg (by grind) (sq_nonneg u3)
      grind
    -- Pure division-free polynomial identity using hfoc1, hfoc2, hfoc3!
    have h_poly :
        (b1 * u1 + b2 * u2 + b3 * u3) * (b1 * u1 + b2 * u2 + b3 * u3) * sigma_f +
        (v1 * (u1 * u1) + v2 * (u2 * u2) + v3 * (u3 * u3)) =
        A * (A * ((b1 * w1 + b2 * w2 + b3 * w3) * (b1 * w1 + b2 * w2 + b3 * w3) * sigma_f +
                  (v1 * (w1 * w1) + v2 * (w2 * w2) + v3 * (w3 * w3))) - C * C) := by
      dsimp [u1, u2, u3, A, C]
      grind
    rw [h_poly] at hu_nn
    have h_div :
        0 ≤ (A * (A * ((b1 * w1 + b2 * w2 + b3 * w3) * (b1 * w1 + b2 * w2 + b3 * w3) * sigma_f +
                       (v1 * (w1 * w1) + v2 * (w2 * w2) + v3 * (w3 * w3))) - C * C)) / A :=
      div_nonneg_of_nonneg_pos hu_nn hA_pos
    have hA_ne : A ≠ 0 := by grind
    have h_cancel :
        (A * (A * ((b1 * w1 + b2 * w2 + b3 * w3) * (b1 * w1 + b2 * w2 + b3 * w3) * sigma_f +
                   (v1 * (w1 * w1) + v2 * (w2 * w2) + v3 * (w3 * w3))) - C * C)) / A =
        A * ((b1 * w1 + b2 * w2 + b3 * w3) * (b1 * w1 + b2 * w2 + b3 * w3) * sigma_f +
             (v1 * (w1 * w1) + v2 * (w2 * w2) + v3 * (w3 * w3))) - C * C := by grind
    rw [h_cancel] at h_div
    dsimp [A, C] at h_div
    grind

/--
  Theorem 3a (HRT Note 2 Zero-Degree Homogeneity & Global Cauchy-Schwarz Sharpe Optimality):
  1. Scaling weights by any `a ≠ 0` leaves squared Sharpe Ratio `(alpha'w)^2 / (w' Sigma_r w)` invariant.
  2. For EVERY portfolio `w = (w1, w2, w3)`, `(alpha'w)^2 ≤ (alpha' Sigma_r^{-1} alpha) * (w' Sigma_r w)`,
     proved via exact calculus-free quadratic-form completion of squares!
  3. At `w_star = Sigma_r^{-1} * alpha`, squared Sharpe achieves `alpha' * Sigma_r^{-1} * alpha` exactly.
-/
theorem thm3a_sharpe_homogeneity_and_global_optimality
    (b1 b2 b3 sigma_f v1 v2 v3 a1 a2 a3 w1 w2 w3 scale : F)
    (hsf : 0 < sigma_f) (hv1 : 0 < v1) (hv2 : 0 < v2) (hv3 : 0 < v3) :
    let (ws1, ws2, ws3) := woodburySolve3 b1 b2 b3 sigma_f v1 v2 v3 a1 a2 a3
    let sr2_star := a1 * ws1 + a2 * ws2 + a3 * ws3
    let aw := a1 * w1 + a2 * w2 + a3 * w3
    let wSw := factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 w1 w2 w3
    ((scale ≠ 0 ∧ wSw ≠ 0) →
      ((a1 * (scale * w1) + a2 * (scale * w2) + a3 * (scale * w3)) *
       (a1 * (scale * w1) + a2 * (scale * w2) + a3 * (scale * w3))) /
      factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 (scale * w1) (scale * w2) (scale * w3) =
      (aw * aw) / wSw)
    ∧ factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 ws1 ws2 ws3 = sr2_star
    ∧ aw * aw ≤ sr2_star * wSw := by
  have h_homog :
      (scale ≠ 0 ∧ factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 w1 w2 w3 ≠ 0) →
      ((a1 * (scale * w1) + a2 * (scale * w2) + a3 * (scale * w3)) *
       (a1 * (scale * w1) + a2 * (scale * w2) + a3 * (scale * w3))) /
      factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 (scale * w1) (scale * w2) (scale * w3) =
      ((a1 * w1 + a2 * w2 + a3 * w3) * (a1 * w1 + a2 * w2 + a3 * w3)) /
      factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 w1 w2 w3 := by
    intro ⟨h_sc, h_wsw⟩
    have h_num_sc :
        (a1 * (scale * w1) + a2 * (scale * w2) + a3 * (scale * w3)) *
        (a1 * (scale * w1) + a2 * (scale * w2) + a3 * (scale * w3)) =
        (scale * scale) * ((a1 * w1 + a2 * w2 + a3 * w3) * (a1 * w1 + a2 * w2 + a3 * w3)) := by
      grind
    have h_den_sc :
        factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 (scale * w1) (scale * w2) (scale * w3) =
        (scale * scale) * factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 w1 w2 w3 := by
      dsimp [factorPortVar3]; grind
    rw [h_num_sc, h_den_sc]
    grind
  have h_inv := thm2a_woodbury_precision_exact_inverse b1 b2 b3 sigma_f v1 v2 v3 a1 a2 a3 hsf hv1 hv2 hv3
  rcases h_eq : woodburySolve3 b1 b2 b3 sigma_f v1 v2 v3 a1 a2 a3 with ⟨ws1, ws2, ws3⟩
  rw [h_eq] at h_inv
  dsimp [factorCovMul3] at h_inv
  have hf1 : b1 * sigma_f * (b1 * ws1 + b2 * ws2 + b3 * ws3) + v1 * ws1 = a1 := by grind
  have hf2 : b2 * sigma_f * (b1 * ws1 + b2 * ws2 + b3 * ws3) + v2 * ws2 = a2 := by grind
  have hf3 : b3 * sigma_f * (b1 * ws1 + b2 * ws2 + b3 * ws3) + v3 * ws3 = a3 := by grind
  have h_cs := foc_implies_cauchy_schwarz3
    b1 b2 b3 sigma_f v1 v2 v3 a1 a2 a3 ws1 ws2 ws3 w1 w2 w3 hsf hv1 hv2 hv3 hf1 hf2 hf3
  dsimp
  exact ⟨h_homog, h_cs.1, h_cs.2⟩

/-- 3-scalar Woodbury parallel Sharpe kernel identities (isolated from asset variables). -/
theorem scalar_woodbury_par_kernel (mu_f He sigma_f : F)
    (hsf : sigma_f ≠ 0) (hHe : He ≠ 0)
    (hcap : 1 / sigma_f + He ≠ 0) (hden : sigma_f + 1 / He ≠ 0) :
    mu_f * He * (mu_f - (mu_f * He) / (1 / sigma_f + He)) =
      (mu_f * mu_f) * (He - (He * He) / (1 / sigma_f + He))
    ∧ (mu_f * mu_f) * (He - (He * He) / (1 / sigma_f + He)) =
      (mu_f * mu_f) / (sigma_f + 1 / He) := by
  refine ⟨by grind, by grind⟩

/-- 4-scalar homoskedastic HRT blog parallel Sharpe formula identity. -/
theorem scalar_homosked_par_kernel (mu_f H sigma sigma_f : F)
    (hsf : sigma_f ≠ 0) (hsig : sigma ≠ 0) (hH : H ≠ 0)
    (hcap : (sigma * sigma) / sigma_f + H ≠ 0) (hden : sigma_f + (sigma * sigma) / H ≠ 0) :
    (1 / (sigma * sigma)) * (mu_f * mu_f) * (H - (H * H) / ((sigma * sigma) / sigma_f + H)) =
      (mu_f * mu_f) / (sigma_f + (sigma * sigma) / H) := by
  grind

/--
  Theorem 3b (HRT Parallel / Orthogonal Sharpe Squared Decomposition):
  Decompose expected returns `alpha = B * mu_f + mu_eps` under GLS orthogonality
  `B' * Sigma_eps^{-1} * mu_eps = 0` with `H_eps = B' * Sigma_eps^{-1} * B > 0`.
  1. Heteroskedastic exact decomposition:
     `alpha' * Sigma_r^{-1} * alpha = mu_eps' * Sigma_eps^{-1} * mu_eps + mu_f^2 * (H_eps - H_eps^2 / (1/sigma_f + H_eps))`
     `= mu_eps' * Sigma_eps^{-1} * mu_eps + mu_f^2 / (sigma_f + 1 / H_eps)`.
  2. Homoskedastic HRT blog formula (`v_i = sigma^2`, `H = B'B > 0`):
     `sigma^{-2} * (||mu_eps||^2 + mu_f^2 * (H - H^2 / (sigma^2 / sigma_f + H)))`
     `= ||mu_eps||^2 / sigma^2 + mu_f^2 / (sigma_f + sigma^2 / H)`.
-/
theorem thm3b_hrt_parallel_orthogonal_sharpe_decomposition
    (b1 b2 b3 sigma_f v1 v2 v3 mu_f me1 me2 me3 sigma H : F)
    (hsf : 0 < sigma_f) (hv1 : 0 < v1) (hv2 : 0 < v2) (hv3 : 0 < v3)
    (h_gls_orth : b1 * me1 / v1 + b2 * me2 / v2 + b3 * me3 / v3 = 0)
    (h_heps_pos : 0 < (b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3)
    (hsig : 0 < sigma) (hH : 0 < H) :
    let a1 := b1 * mu_f + me1
    let a2 := b2 * mu_f + me2
    let a3 := b3 * mu_f + me3
    let H_eps := (b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3
    let (ws1, ws2, ws3) := woodburySolve3 b1 b2 b3 sigma_f v1 v2 v3 a1 a2 a3
    let sr2_total := a1 * ws1 + a2 * ws2 + a3 * ws3
    let sr2_perp := (me1 * me1) / v1 + (me2 * me2) / v2 + (me3 * me3) / v3
    sr2_total = sr2_perp + (mu_f * mu_f) * (H_eps - (H_eps * H_eps) / (1 / sigma_f + H_eps))
    ∧ sr2_total = sr2_perp + (mu_f * mu_f) / (sigma_f + 1 / H_eps)
    ∧ (1 / (sigma * sigma)) * (mu_f * mu_f) * (H - (H * H) / ((sigma * sigma) / sigma_f + H)) =
      (mu_f * mu_f) / (sigma_f + (sigma * sigma) / H) := by
  dsimp [woodburySolve3]
  have h01 : (0 : F) < 1 := OrderedRing.zero_lt_one
  have h_inv_sf : 0 < 1 / sigma_f := div_pos_of_pos h01 hsf
  have hsf_ne : sigma_f ≠ 0 := by grind
  have hv1_ne : v1 ≠ 0 := by grind
  have hv2_ne : v2 ≠ 0 := by grind
  have hv3_ne : v3 ≠ 0 := by grind
  have hsig_ne : sigma ≠ 0 := by grind
  have hH_ne : H ≠ 0 := by grind
  have hHe_ne : ((b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3) ≠ 0 := by grind
  have h_cap_pos : 0 < 1 / sigma_f + ((b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3) := by grind
  have h_cap_ne : 1 / sigma_f + ((b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3) ≠ 0 := by grind
  have h_inv_he : 0 < 1 / ((b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3) :=
    div_pos_of_pos h01 h_heps_pos
  have h_den2_pos : 0 < sigma_f + 1 / ((b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3) := by grind
  have h_den2_ne : sigma_f + 1 / ((b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3) ≠ 0 := by grind
  have h_num :
      (b1 * (b1 * mu_f + me1) / v1 + b2 * (b2 * mu_f + me2) / v2 + b3 * (b3 * mu_f + me3) / v3) =
      mu_f * ((b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3) := by grind
  have h_dot : ∀ (P : F),
      (b1 * mu_f + me1) * ((b1 * mu_f + me1) / v1 - b1 / v1 * P) +
      (b2 * mu_f + me2) * ((b2 * mu_f + me2) / v2 - b2 / v2 * P) +
      (b3 * mu_f + me3) * ((b3 * mu_f + me3) / v3 - b3 / v3 * P) =
      ((me1 * me1) / v1 + (me2 * me2) / v2 + (me3 * me3) / v3) +
      mu_f * ((b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3) * (mu_f - P) := by
    intro P; grind
  have h_sc := scalar_woodbury_par_kernel
    mu_f ((b1 * b1) / v1 + (b2 * b2) / v2 + (b3 * b3) / v3) sigma_f
    hsf_ne hHe_ne h_cap_ne h_den2_ne
  have hsig2_pos : 0 < sigma * sigma := mul_pos_of_pos hsig hsig
  have h_hom_cap : (sigma * sigma) / sigma_f + H ≠ 0 := by
    have hq : 0 < (sigma * sigma) / sigma_f := div_pos_of_pos hsig2_pos hsf
    grind
  have h_hom_den : sigma_f + (sigma * sigma) / H ≠ 0 := by
    have hq : 0 < (sigma * sigma) / H := div_pos_of_pos hsig2_pos hH
    grind
  have h_sc3 := scalar_homosked_par_kernel mu_f H sigma sigma_f hsf_ne hsig_ne hH_ne h_hom_cap h_hom_den
  rw [h_num, h_dot]
  refine ⟨?_, ?_, h_sc3⟩
  · rw [h_sc.1]
  · rw [h_sc.1, h_sc.2]

/--
  Theorem 3c (Fundamental Stat-Arb Ceiling on Parallel Alpha vs. Unbounded Orthogonal Alpha):
  1. For every `sigma > 0` and `H > 0` (no matter how many stocks `N` are added or how
     small idiosyncratic volatility `sigma` becomes), parallel factor Sharpe squared
     `mu_f^2 / (sigma_f + sigma^2 / H)` is **strictly bounded above** by pure factor
     Sharpe squared `mu_f^2 / sigma_f` whenever `mu_f ≠ 0`.
  2. Conversely, for ANY target Sharpe-squared threshold `M > 0` and nonzero orthogonal
     alpha energy `E_perp > 0`, whenever `sigma^2 < E_perp / M`, orthogonal Sharpe
     squared `E_perp / sigma^2 > M` strictly exceeds `M`!
-/
theorem thm3c_parallel_ceiling_vs_orthogonal_unbounded
    (mu_f sigma_f sigma H E_perp M : F)
    (hsf : 0 < sigma_f) (hsig : 0 < sigma) (hH : 0 < H)
    (hE : 0 < E_perp) (hM : 0 < M) :
    ((mu_f ≠ 0) → (mu_f * mu_f) / (sigma_f + (sigma * sigma) / H) < (mu_f * mu_f) / sigma_f)
    ∧ ((sigma * sigma < E_perp / M) → M < E_perp / (sigma * sigma)) := by
  have hsig2 : 0 < sigma * sigma := mul_pos_of_pos hsig hsig
  have h_wedge : 0 < (sigma * sigma) / H := div_pos_of_pos hsig2 hH
  have h_den : 0 < sigma_f + (sigma * sigma) / H := by grind
  refine ⟨?_, ?_⟩
  · intro hmf
    have hmf2 : 0 < mu_f * mu_f := sq_pos_of_ne_zero hmf
    have hnum : 0 < (mu_f * mu_f) * ((sigma * sigma) / H) := mul_pos_of_pos hmf2 h_wedge
    have hprod_den : 0 < sigma_f * (sigma_f + (sigma * sigma) / H) := mul_pos_of_pos hsf h_den
    have hdiff_pos : 0 < ((mu_f * mu_f) * ((sigma * sigma) / H)) /
                         (sigma_f * (sigma_f + (sigma * sigma) / H)) :=
      div_pos_of_pos hnum hprod_den
    have hsf_ne : sigma_f ≠ 0 := by grind
    have hden_ne : sigma_f + (sigma * sigma) / H ≠ 0 := by grind
    have h_ident :
        (mu_f * mu_f) / sigma_f - (mu_f * mu_f) / (sigma_f + (sigma * sigma) / H) =
        ((mu_f * mu_f) * ((sigma * sigma) / H)) /
        (sigma_f * (sigma_f + (sigma * sigma) / H)) := by grind
    grind
  · intro h_small
    have h_gap : 0 < E_perp / M - sigma * sigma := by grind
    have hM_prod : 0 < M * (E_perp / M - sigma * sigma) := mul_pos_of_pos hM h_gap
    have hM_ne : M ≠ 0 := by grind
    have heq1 : M * (E_perp / M - sigma * sigma) = E_perp - M * (sigma * sigma) := by grind
    rw [heq1] at hM_prod
    have hq : 0 < (E_perp - M * (sigma * sigma)) / (sigma * sigma) :=
      div_pos_of_pos hM_prod hsig2
    have hsig2_ne : sigma * sigma ≠ 0 := by grind
    have heq2 : (E_perp - M * (sigma * sigma)) / (sigma * sigma) =
                E_perp / (sigma * sigma) - M := by grind
    grind

/-! ### Theorem 4: HRT Ex-Post 4-Way PnL Attribution & Finite-Sample Timing Identity -/

/--
  Theorem 4a (HRT Ex-Post 4-Way Per-Period PnL Attribution):
  Given holdings `w = (w1, w2, w3)`, loadings `B = ((b11,b12), (b21,b22), (b31,b32))`,
  expected & surprise factor returns `f = mu_f + f_tilde`, and expected & surprise idio
  returns `eps = mu_eps + eps_tilde`, realized PnL `w'r` decomposes identically into:
    `factor_tilt_pnl + idio_tilt_pnl + factor_timing_pnl + idio_timing_pnl`
  where `b = B'w` is the low-dimensional portfolio factor exposure sketch.
-/
theorem thm4a_hrt_ex_post_4way_pnl_attribution
    (w1 w2 w3 b11 b12 b21 b22 b31 b32 : F)
    (muf1 muf2 ft1 ft2 me1 me2 me3 et1 et2 et3 : F) :
    let r1 := b11 * (muf1 + ft1) + b12 * (muf2 + ft2) + (me1 + et1)
    let r2 := b21 * (muf1 + ft1) + b22 * (muf2 + ft2) + (me2 + et2)
    let r3 := b31 * (muf1 + ft1) + b32 * (muf2 + ft2) + (me3 + et3)
    let b_exp1 := b11 * w1 + b21 * w2 + b31 * w3
    let b_exp2 := b12 * w1 + b22 * w2 + b32 * w3
    let factor_tilt := b_exp1 * muf1 + b_exp2 * muf2
    let idio_tilt := w1 * me1 + w2 * me2 + w3 * me3
    let factor_timing := b_exp1 * ft1 + b_exp2 * ft2
    let idio_timing := w1 * et1 + w2 * et2 + w3 * et3
    w1 * r1 + w2 * r2 + w3 * r3 =
      factor_tilt + idio_tilt + factor_timing + idio_timing := by
  dsimp
  grind

/--
  Theorem 4b (Exact Finite-Sample Factor-Timing Covariance & Unhedged Drift Wedge):
  Over a multi-period window (`T = 3` periods explicitly), total factor timing PnL
  `∑_t b_t * f_tilde_t` equals `T * cov_T(b, f_tilde) + T * b_bar * f_tilde_bar`.
  In particular, HRT's pure covariance formula `T * cov_T(b, f_tilde)` holds iff
  either average factor exposure vanishes (`b_bar = 0`, factor-neutral stat-arb!)
  or realized sample surprise mean vanishes (`f_tilde_bar = 0`).
-/
theorem thm4b_factor_timing_covariance_and_drift_wedge
    (b1 b2 b3 ft1 ft2 ft3 : F) :
    let h01 : (0 : F) < 1 := OrderedRing.zero_lt_one
    let b_bar := (b1 + b2 + b3) / 3
    let ft_bar := (ft1 + ft2 + ft3) / 3
    let cov_T := ((b1 - b_bar) * (ft1 - ft_bar)
                + (b2 - b_bar) * (ft2 - ft_bar)
                + (b3 - b_bar) * (ft3 - ft_bar)) / 3
    (b1 * ft1 + b2 * ft2 + b3 * ft3 = 3 * cov_T + 3 * b_bar * ft_bar)
    ∧ ((b_bar = 0 ∨ ft_bar = 0) → b1 * ft1 + b2 * ft2 + b3 * ft3 = 3 * cov_T) := by
  dsimp
  have h01 : (0 : F) < 1 := OrderedRing.zero_lt_one
  have h3_ne : (3 : F) ≠ 0 := by grind
  refine ⟨by grind, ?_⟩
  intro h_zero
  cases h_zero with
  | inl hb => grind
  | inr hf => grind

/-! ### Theorem 5: Random Matrix Theory (Marchenko-Pastur) Eigenportfolio Filtering -/

/-- Marchenko-Pastur upper bulk edge `lambda_+ = sigma_noise^2 * (1 + sqrt_q)^2`. -/
def mpUpperEdge (sigma_noise_sq sqrt_q : F) : F :=
  sigma_noise_sq * ((1 + sqrt_q) * (1 + sqrt_q))

/-- Marchenko-Pastur lower bulk edge `lambda_- = sigma_noise^2 * (1 - sqrt_q)^2`. -/
def mpLowerEdge (sigma_noise_sq sqrt_q : F) : F :=
  sigma_noise_sq * ((1 - sqrt_q) * (1 - sqrt_q))

/--
  Theorem 5a (Marchenko-Pastur Bulk Spectral Geometry):
  For `sigma_noise_sq > 0`, `sqrt_q > 0` with `sqrt_q^2 = q`:
  1. Bulk width `lambda_+ - lambda_- = 4 * sigma_noise_sq * sqrt_q > 0`,
  2. Bulk center `(lambda_+ + lambda_-) / 2 = sigma_noise_sq * (1 + q)`,
  3. Edge product `lambda_+ * lambda_- = sigma_noise_sq^2 * (1 - q)^2 ≥ 0`.
-/
theorem thm5a_marchenko_pastur_spectral_geometry
    (sigma_noise_sq sqrt_q q : F)
    (hsig : 0 < sigma_noise_sq) (hsq : 0 < sqrt_q) (hq : sqrt_q * sqrt_q = q) :
    let lp := mpUpperEdge sigma_noise_sq sqrt_q
    let lm := mpLowerEdge sigma_noise_sq sqrt_q
    (lp - lm = 4 * sigma_noise_sq * sqrt_q)
    ∧ (0 < lp - lm)
    ∧ ((lp + lm) / 2 = sigma_noise_sq * (1 + q))
    ∧ (lp * lm = (sigma_noise_sq * sigma_noise_sq) * ((1 - q) * (1 - q))) := by
  dsimp [mpUpperEdge, mpLowerEdge]
  have h01 : (0 : F) < 1 := OrderedRing.zero_lt_one
  have h4 : (0 : F) < 4 := by grind
  have h2_ne : (2 : F) ≠ 0 := by grind
  have h_pos : 0 < 4 * sigma_noise_sq * sqrt_q :=
    mul_pos_of_pos (mul_pos_of_pos h4 hsig) hsq
  refine ⟨by grind, ?_, by grind, by grind⟩
  grind

/--
  Theorem 5b (2-Week Overlapping-Horizon Spurious Eigenportfolio Edge Inflation):
  At a 2-week (`H = 10` day) horizon, autocorrelation or overlapping return windows
  reduce effective sample size `T_eff < T`, raising aspect-ratio root `0 < sqrt_q < sqrt_q_eff`.
  1. The true correlated-noise MP threshold strictly exceeds the naive IID threshold:
     `mpUpperEdge(sigma_noise_sq, sqrt_q) < mpUpperEdge(sigma_noise_sq, sqrt_q_eff)`.
  2. There exists a strictly non-empty spurious zone (`lam_spurious`) that pierces the
     naive IID MP bound (`lam_spurious > lambda_+^{IID}`) yet lies strictly inside the
     true effective-sample noise bulk (`lam_spurious < lambda_+^{eff}`)!
-/
theorem thm5b_overlapping_2w_horizon_inflates_spurious_mp_edge
    (sigma_noise_sq sqrt_q sqrt_q_eff : F)
    (hsig : 0 < sigma_noise_sq) (hq : 0 < sqrt_q) (h_eff : sqrt_q < sqrt_q_eff) :
    let lp_iid := mpUpperEdge sigma_noise_sq sqrt_q
    let lp_eff := mpUpperEdge sigma_noise_sq sqrt_q_eff
    let lam_spurious := (lp_iid + lp_eff) / 2
    lp_iid < lp_eff ∧ lp_iid < lam_spurious ∧ lam_spurious < lp_eff := by
  dsimp [mpUpperEdge]
  have h01 : (0 : F) < 1 := OrderedRing.zero_lt_one
  have h2_ne : (2 : F) ≠ 0 := by grind
  have h_diff_q : 0 < sqrt_q_eff - sqrt_q := by grind
  have h_sum_q : 0 < 2 + sqrt_q + sqrt_q_eff := by grind
  have h_gap : 0 < sigma_noise_sq * (sqrt_q_eff - sqrt_q) * (2 + sqrt_q + sqrt_q_eff) :=
    mul_pos_of_pos (mul_pos_of_pos hsig h_diff_q) h_sum_q
  have h_ident :
      sigma_noise_sq * ((1 + sqrt_q_eff) * (1 + sqrt_q_eff)) -
      sigma_noise_sq * ((1 + sqrt_q) * (1 + sqrt_q)) =
      sigma_noise_sq * (sqrt_q_eff - sqrt_q) * (2 + sqrt_q + sqrt_q_eff) := by grind
  have h_lt :
      sigma_noise_sq * ((1 + sqrt_q) * (1 + sqrt_q)) <
      sigma_noise_sq * ((1 + sqrt_q_eff) * (1 + sqrt_q_eff)) := by grind
  have h2_pos : (0 : F) < 2 := by grind
  have h_half_gap :
      0 < (sigma_noise_sq * ((1 + sqrt_q_eff) * (1 + sqrt_q_eff)) -
           sigma_noise_sq * ((1 + sqrt_q) * (1 + sqrt_q))) / 2 :=
    div_pos_of_pos (by grind) h2_pos
  refine ⟨h_lt, by grind, by grind⟩

/--
  Theorem 5c (Trace-Preserving RMT Bulk Clipping Lifts Zero Modes & Isolates True Spikes):
  Suppose eigenvalues `(lam1, lam2, lam3)` consist of one RMT signal spike `lam1 > lp`
  and two bulk modes `0 ≤ lam3 ≤ lam2 ≤ lp` with non-degenerate bulk trace `lam2 + lam3 > 0`
  (covering `lam3 = 0` in the `T < N` rank-deficient regime!). Replacing `(lam2, lam3)`
  with `lam_bulk = (lam2 + lam3) / 2`:
  1. Preserves exact total spectral trace: `lam1 + lam_bulk + lam_bulk = lam1 + lam2 + lam3`,
  2. Guarantees `0 < lam_bulk` and strictly positive factor variance `0 < lam1 - lam_bulk`,
  3. Makes the clipped quadratic form `lam1 * z1^2 + lam_bulk * (z2^2 + z3^2)` **strictly
     positive** for every non-zero eigen-coordinate vector `(z1, z2, z3) ≠ 0`.
-/
theorem thm5c_rmt_bulk_clipping_trace_and_pos_def
    (lam1 lam2 lam3 lp z1 z2 z3 : F)
    (h_bulk_pos : 0 < lam2 + lam3)
    (h_l2_ub : lam2 ≤ lp) (h_l3_ub : lam3 ≤ lp)
    (h_spike : lp < lam1)
    (hz_nz : z1 ≠ 0 ∨ z2 ≠ 0 ∨ z3 ≠ 0) :
    let lam_bulk := (lam2 + lam3) / 2
    (lam1 + lam_bulk + lam_bulk = lam1 + lam2 + lam3)
    ∧ (0 < lam_bulk)
    ∧ (0 < lam1 - lam_bulk)
    ∧ (0 < lam1 * (z1 * z1) + lam_bulk * (z2 * z2 + z3 * z3)) := by
  dsimp
  have h01 : (0 : F) < 1 := OrderedRing.zero_lt_one
  have h2_pos : (0 : F) < 2 := by grind
  have h2_ne : (2 : F) ≠ 0 := by grind
  have h_lb_pos : 0 < (lam2 + lam3) / 2 := div_pos_of_pos h_bulk_pos h2_pos
  have h_lb_le_lp : (lam2 + lam3) / 2 ≤ lp := by
    have h_sum_le : 0 ≤ 2 * lp - (lam2 + lam3) := by grind
    have h_q : 0 ≤ (2 * lp - (lam2 + lam3)) / 2 := div_nonneg_of_nonneg_pos h_sum_le h2_pos
    grind
  have h_l1_pos : 0 < lam1 := by grind
  have h_quad_pos : 0 < lam1 * (z1 * z1) + ((lam2 + lam3) / 2) * (z2 * z2 + z3 * z3) := by
    have hz1_nn : 0 ≤ lam1 * (z1 * z1) := mul_nonneg_of_nonneg (by grind) (sq_nonneg z1)
    have hz2_nn : 0 ≤ ((lam2 + lam3) / 2) * (z2 * z2) :=
      mul_nonneg_of_nonneg (by grind) (sq_nonneg z2)
    have hz3_nn : 0 ≤ ((lam2 + lam3) / 2) * (z3 * z3) :=
      mul_nonneg_of_nonneg (by grind) (sq_nonneg z3)
    cases hz_nz with
    | inl h1 =>
      have hp : 0 < lam1 * (z1 * z1) := mul_pos_of_pos h_l1_pos (sq_pos_of_ne_zero h1)
      grind
    | inr h23 =>
      cases h23 with
      | inl h2 =>
        have hp : 0 < ((lam2 + lam3) / 2) * (z2 * z2) :=
          mul_pos_of_pos h_lb_pos (sq_pos_of_ne_zero h2)
        grind
      | inr h3 =>
        have hp : 0 < ((lam2 + lam3) / 2) * (z3 * z3) :=
          mul_pos_of_pos h_lb_pos (sq_pos_of_ne_zero h3)
        grind
  refine ⟨by grind, h_lb_pos, by grind, h_quad_pos⟩

/--
  Theorem 5d (Exact Unit-Diagonal Correlation Normalization -> HRT Factor + Diagonal Bridge):
  Let `v1 = (c, s)`, `v2 = (-s, c)` be any orthonormal eigenbasis (`c^2 + s^2 = 1`),
  `lam1 > lam_bulk > 0`, and `s1, s2 > 0` be asset volatilities.
  Define `C_raw = lam1 * v1 * v1' + lam_bulk * v2 * v2'` with diagonal `(om1, om2)`.
  Suppose square roots `r1^2 = om1`, `r2^2 = om2` (`r1, r2 > 0`) normalize `C_norm = Omega^{-1/2} C_raw Omega^{-1/2}`.
  Then `Sigma_rmt = D_sig * C_norm * D_sig`:
  1. Preserves exact marginal asset variances `[Sigma_rmt]_{11} = s1^2`, `[Sigma_rmt]_{22} = s2^2`,
  2. Decomposes **identically** into HRT's linear factor + diagonal idiosyncratic form
     `Sigma_rmt = B_rmt * (lam1 - lam_bulk) * B_rmt' + diag(eps_var1, eps_var2)`
     with `B_rmt = (s1 * c / r1, s2 * s / r2)` and strictly positive idiosyncratic
     variances `eps_var_i = s_i^2 * lam_bulk / om_i > 0`!
-/
theorem thm5d_rmt_unit_diag_normalization_factor_bridge
    (c s lam1 lam_bulk s1 s2 r1 r2 : F)
    (h_orth : c * c + s * s = 1)
    (hlb : 0 < lam_bulk) (h_spike : lam_bulk < lam1)
    (hs1 : 0 < s1) (hs2 : 0 < s2)
    (hr1 : 0 < r1) (hr2 : 0 < r2)
    (h_om1 : r1 * r1 = lam1 * (c * c) + lam_bulk * (s * s))
    (h_om2 : r2 * r2 = lam1 * (s * s) + lam_bulk * (c * c)) :
    let om1 := lam1 * (c * c) + lam_bulk * (s * s)
    let om2 := lam1 * (s * s) + lam_bulk * (c * c)
    let c_raw_12 := (lam1 - lam_bulk) * (c * s)
    -- Normalized covariance entries [D_sig * Omega^{-1/2} * C_raw * Omega^{-1/2} * D_sig]:
    let sig_11 := (s1 / r1) * om1 * (s1 / r1)
    let sig_22 := (s2 / r2) * om2 * (s2 / r2)
    let sig_12 := (s1 / r1) * c_raw_12 * (s2 / r2)
    -- HRT factor + diagonal representation:
    let b_rmt_1 := s1 * c / r1
    let b_rmt_2 := s2 * s / r2
    let sigma_f := lam1 - lam_bulk
    let eps_var_1 := (s1 * s1) * lam_bulk / om1
    let eps_var_2 := (s2 * s2) * lam_bulk / om2
    (sig_11 = s1 * s1 ∧ sig_22 = s2 * s2)
    ∧ (sig_11 = (b_rmt_1 * b_rmt_1) * sigma_f + eps_var_1)
    ∧ (sig_22 = (b_rmt_2 * b_rmt_2) * sigma_f + eps_var_2)
    ∧ (sig_12 = b_rmt_1 * sigma_f * b_rmt_2)
    ∧ (0 < eps_var_1 ∧ 0 < eps_var_2) := by
  dsimp
  have hr1_ne : r1 ≠ 0 := by grind
  have hr2_ne : r2 ≠ 0 := by grind
  have hom1_pos : 0 < lam1 * (c * c) + lam_bulk * (s * s) := by
    have hr1_sq : 0 < r1 * r1 := mul_pos_of_pos hr1 hr1
    grind
  have hom2_pos : 0 < lam1 * (s * s) + lam_bulk * (c * c) := by
    have hr2_sq : 0 < r2 * r2 := mul_pos_of_pos hr2 hr2
    grind
  have hom1_ne : lam1 * (c * c) + lam_bulk * (s * s) ≠ 0 := by grind
  have hom2_ne : lam1 * (s * s) + lam_bulk * (c * c) ≠ 0 := by grind
  have heps1_pos : 0 < (s1 * s1) * lam_bulk / (lam1 * (c * c) + lam_bulk * (s * s)) :=
    div_pos_of_pos (mul_pos_of_pos (mul_pos_of_pos hs1 hs1) hlb) hom1_pos
  have heps2_pos : 0 < (s2 * s2) * lam_bulk / (lam1 * (s * s) + lam_bulk * (c * c)) :=
    div_pos_of_pos (mul_pos_of_pos (mul_pos_of_pos hs2 hs2) hlb) hom2_pos
  refine ⟨⟨by grind, by grind⟩, by grind, by grind, by grind, ⟨heps1_pos, heps2_pos⟩⟩

/-! ### Theorem 6: 2-Week Turnover-Penalized Woodbury Step & H-Bar Purging Invariant -/

/--
  2-week stat-arb quadratic utility with risk aversion `gamma` and diagonal transaction-cost
  turnover penalty `kappa * D_tc` anchored at prior holdings `w0`:
    `U(w) = alpha'w - (gamma / 2) * w' Sigma_r w - (kappa / 2) * (w - w0)' D_tc (w - w0)`.
-/
def statArbTurnoverUtility3
    (b1 b2 b3 sigma_f v1 v2 v3 gamma kappa tc1 tc2 tc3 a1 a2 a3 w01 w02 w03 w1 w2 w3 : F) : F :=
  (a1 * w1 + a2 * w2 + a3 * w3)
  - (1 / 2) * gamma * factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 w1 w2 w3
  - (1 / 2) * kappa * (tc1 * ((w1 - w01) * (w1 - w01))
                     + tc2 * ((w2 - w02) * (w2 - w02))
                     + tc3 * ((w3 - w03) * (w3 - w03)))

/--
  Theorem 6a (Global Optimality of 2-Week Turnover-Penalized Woodbury Portfolio Step):
  Define effective factor variance `sigma_f_eff = gamma * sigma_f`, effective diagonal
  risk `v_eff_i = gamma * v_i + kappa * tc_i`, and effective signal
  `alpha_eff_i = alpha_i + kappa * tc_i * w0_i`.
  Then `w_star = woodburySolve3(B, sigma_f_eff, v_eff, alpha_eff)` is the **unique global
  maximizer** of `statArbTurnoverUtility3`, preserving `O(Nm^2 + N)` Woodbury complexity!
-/
theorem thm6a_turnover_penalized_2w_woodbury_optimality
    (b1 b2 b3 sigma_f v1 v2 v3 gamma kappa tc1 tc2 tc3 a1 a2 a3 w01 w02 w03 w1 w2 w3 : F)
    (hsf : 0 < sigma_f) (hv1 : 0 < v1) (hv2 : 0 < v2) (hv3 : 0 < v3)
    (hg : 0 < gamma) (hk : 0 ≤ kappa)
    (htc1 : 0 ≤ tc1) (htc2 : 0 ≤ tc2) (htc3 : 0 ≤ tc3) :
    let sf_eff := gamma * sigma_f
    let ve1 := gamma * v1 + kappa * tc1
    let ve2 := gamma * v2 + kappa * tc2
    let ve3 := gamma * v3 + kappa * tc3
    let ae1 := a1 + kappa * tc1 * w01
    let ae2 := a2 + kappa * tc2 * w02
    let ae3 := a3 + kappa * tc3 * w03
    let (ws1, ws2, ws3) := woodburySolve3 b1 b2 b3 sf_eff ve1 ve2 ve3 ae1 ae2 ae3
    statArbTurnoverUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma kappa tc1 tc2 tc3 a1 a2 a3 w01 w02 w03 ws1 ws2 ws3 -
    statArbTurnoverUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma kappa tc1 tc2 tc3 a1 a2 a3 w01 w02 w03 w1 w2 w3 =
      (1 / 2) * factorPortVar3 b1 b2 b3 sf_eff ve1 ve2 ve3 (w1 - ws1) (w2 - ws2) (w3 - ws3)
    ∧ statArbTurnoverUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma kappa tc1 tc2 tc3 a1 a2 a3 w01 w02 w03 w1 w2 w3 ≤
      statArbTurnoverUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma kappa tc1 tc2 tc3 a1 a2 a3 w01 w02 w03 ws1 ws2 ws3 := by
  have hsf_eff : 0 < gamma * sigma_f := mul_pos_of_pos hg hsf
  have hve1 : 0 < gamma * v1 + kappa * tc1 := by
    have hp : 0 < gamma * v1 := mul_pos_of_pos hg hv1
    have hnn : 0 ≤ kappa * tc1 := mul_nonneg_of_nonneg hk htc1
    grind
  have hve2 : 0 < gamma * v2 + kappa * tc2 := by
    have hp : 0 < gamma * v2 := mul_pos_of_pos hg hv2
    have hnn : 0 ≤ kappa * tc2 := mul_nonneg_of_nonneg hk htc2
    grind
  have hve3 : 0 < gamma * v3 + kappa * tc3 := by
    have hp : 0 < gamma * v3 := mul_pos_of_pos hg hv3
    have hnn : 0 ≤ kappa * tc3 := mul_nonneg_of_nonneg hk htc3
    grind
  have h_foc := thm2a_woodbury_precision_exact_inverse
    b1 b2 b3 (gamma * sigma_f)
    (gamma * v1 + kappa * tc1) (gamma * v2 + kappa * tc2) (gamma * v3 + kappa * tc3)
    (a1 + kappa * tc1 * w01) (a2 + kappa * tc2 * w02) (a3 + kappa * tc3 * w03)
    hsf_eff hve1 hve2 hve3
  -- Keep (ws1, ws2, ws3) abstract via rcases so grind only sees pure degree-2 polynomials!
  rcases h_eq : woodburySolve3 b1 b2 b3 (gamma * sigma_f)
    (gamma * v1 + kappa * tc1) (gamma * v2 + kappa * tc2) (gamma * v3 + kappa * tc3)
    (a1 + kappa * tc1 * w01) (a2 + kappa * tc2 * w02) (a3 + kappa * tc3 * w03) with ⟨ws1, ws2, ws3⟩
  rw [h_eq] at h_foc
  dsimp [factorCovMul3] at h_foc
  have hf1 : b1 * (gamma * sigma_f) * (b1 * ws1 + b2 * ws2 + b3 * ws3) +
             (gamma * v1 + kappa * tc1) * ws1 = a1 + kappa * tc1 * w01 := by grind
  have hf2 : b2 * (gamma * sigma_f) * (b1 * ws1 + b2 * ws2 + b3 * ws3) +
             (gamma * v2 + kappa * tc2) * ws2 = a2 + kappa * tc2 * w02 := by grind
  have hf3 : b3 * (gamma * sigma_f) * (b1 * ws1 + b2 * ws2 + b3 * ws3) +
             (gamma * v3 + kappa * tc3) * ws3 = a3 + kappa * tc3 * w03 := by grind
  dsimp
  have h01 : (0 : F) < 1 := OrderedRing.zero_lt_one
  have h2_pos : (0 : F) < 2 := by grind
  have h2_ne : (2 : F) ≠ 0 := by grind
  have h_quad_ident :
      statArbTurnoverUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma kappa tc1 tc2 tc3 a1 a2 a3 w01 w02 w03 ws1 ws2 ws3 -
      statArbTurnoverUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma kappa tc1 tc2 tc3 a1 a2 a3 w01 w02 w03 w1 w2 w3 =
      (1 / 2) * factorPortVar3 b1 b2 b3 (gamma * sigma_f)
        (gamma * v1 + kappa * tc1) (gamma * v2 + kappa * tc2) (gamma * v3 + kappa * tc3)
        (w1 - ws1) (w2 - ws2) (w3 - ws3) := by
    dsimp [statArbTurnoverUtility3, factorPortVar3]
    grind
  have h_var_nn :
      0 ≤ factorPortVar3 b1 b2 b3 (gamma * sigma_f)
        (gamma * v1 + kappa * tc1) (gamma * v2 + kappa * tc2) (gamma * v3 + kappa * tc3)
        (w1 - ws1) (w2 - ws2) (w3 - ws3) := by
    dsimp [factorPortVar3]
    have hf : 0 ≤ (b1 * (w1 - ws1) + b2 * (w2 - ws2) + b3 * (w3 - ws3)) *
                  (b1 * (w1 - ws1) + b2 * (w2 - ws2) + b3 * (w3 - ws3)) * (gamma * sigma_f) :=
      mul_nonneg_of_nonneg (sq_nonneg _) (by grind)
    have h1 : 0 ≤ (gamma * v1 + kappa * tc1) * ((w1 - ws1) * (w1 - ws1)) :=
      mul_nonneg_of_nonneg (by grind) (sq_nonneg _)
    have h2 : 0 ≤ (gamma * v2 + kappa * tc2) * ((w2 - ws2) * (w2 - ws2)) :=
      mul_nonneg_of_nonneg (by grind) (sq_nonneg _)
    have h3 : 0 ≤ (gamma * v3 + kappa * tc3) * ((w3 - ws3) * (w3 - ws3)) :=
      mul_nonneg_of_nonneg (by grind) (sq_nonneg _)
    grind
  have hhalf_nn : (0 : F) ≤ 1 / 2 := by
    have hp : (0 : F) < 1 / 2 := div_pos_of_pos h01 h2_pos
    grind
  have h_diff_nn :
      0 ≤ (1 / 2) * factorPortVar3 b1 b2 b3 (gamma * sigma_f)
        (gamma * v1 + kappa * tc1) (gamma * v2 + kappa * tc2) (gamma * v3 + kappa * tc3)
        (w1 - ws1) (w2 - ws2) (w3 - ws3) :=
    mul_nonneg_of_nonneg hhalf_nn h_var_nn
  have h_ineq :
      statArbTurnoverUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma kappa tc1 tc2 tc3 a1 a2 a3 w01 w02 w03 w1 w2 w3 ≤
      statArbTurnoverUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma kappa tc1 tc2 tc3 a1 a2 a3 w01 w02 w03 ws1 ws2 ws3 := by
    grind
  rw [h_eq]
  exact ⟨h_quad_ident, h_ineq⟩

/--
  Theorem 6b (Exact H-Bar Purging Invariant for 2-Week `H = 10` Forward Return Labels):
  For holding horizon `H > 0`, a training observation at `t_train` evaluates forward return
  over `[t_train, t_train + H)` and a subsequent test observation at `t_test ≥ t_train`
  evaluates `[t_test, t_test + H)`.
  1. Zero temporal overlap (`t_train + H ≤ t_test`) holds **if and only if** `t_test - t_train ≥ H`.
  2. Without purging (`t_test - t_train < H`), the shared forward-return overlap length
     `(t_train + H) - t_test` is **strictly positive** (leaking test returns into training!).
-/
theorem thm6b_2w_horizon_purging_zero_overlap_iff
    (t_train t_test H : F)
    (hH : 0 < H) (h_order : t_train ≤ t_test) :
    (t_train + H ≤ t_test ↔ H ≤ t_test - t_train)
    ∧ (t_test - t_train < H ↔ 0 < (t_train + H) - t_test) := by
  grind

/-! ### Theorem 7: Active-Extension KKT Covariance-Orthogonality & Fractional-Kelly Growth -/

/-- Factor-model bilinear covariance `x' * Sigma_r * y = (B'x) * sigma_f * (B'y) + x' * Sigma_eps * y`. -/
def factorPortCov3 (b1 b2 b3 sigma_f v1 v2 v3 x1 x2 x3 y1 y2 y3 : F) : F :=
  (b1 * x1 + b2 * x2 + b3 * x3) * sigma_f * (b1 * y1 + b2 * y2 + b3 * y3)
  + (v1 * x1 * y1 + v2 * x2 * y2 + v3 * x3 * y3)

/-- Mean-variance utility `w' * mu - (gamma / 2) * w' * Sigma_r * w` under full factor + RMT covariance. -/
def activeExtUtility3 (b1 b2 b3 sigma_f v1 v2 v3 gamma m1 m2 m3 w1 w2 w3 : F) : F :=
  (w1 * m1 + w2 * m2 + w3 * m3)
  - (gamma / 2) * factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 w1 w2 w3

/--
  Closed-form Woodbury KKT Active-Extension Solver (`w* = w_beta + w_perp`):
  Maximizes `w' * mu - (gamma / 2) * w' * Sigma_r * w` subject to `c' * w = beta_target`,
  returning `(w_beta, w_perp)` where `w_beta` is the minimum-variance target-exposure core
  and `w_perp` is the zero-exposure active fundamental L/S overlay.
-/
def activeExtDecomp3
    (b1 b2 b3 sigma_f v1 v2 v3 gamma c1 c2 c3 beta_target m1 m2 m3 : F) :
    (F × F × F) × (F × F × F) :=
  let (u1, u2, u3) := woodburySolve3 b1 b2 b3 sigma_f v1 v2 v3 c1 c2 c3
  let (z1, z2, z3) := woodburySolve3 b1 b2 b3 sigma_f v1 v2 v3 m1 m2 m3
  let sc := c1 * u1 + c2 * u2 + c3 * u3
  let k_b := beta_target / sc
  let k_p := (c1 * z1 + c2 * z2 + c3 * z3) / sc
  let wb1 := k_b * u1
  let wb2 := k_b * u2
  let wb3 := k_b * u3
  let wp1 := (z1 - k_p * u1) / gamma
  let wp2 := (z2 - k_p * u2) / gamma
  let wp3 := (z3 - k_p * u3) / gamma
  ((wb1, wb2, wb3), (wp1, wp2, wp3))

/--
  Theorem 7a (Active-Extension KKT Covariance-Orthogonality & Global Optimality):
  Let `Sigma_r = B * sigma_f * B' + diag(v1, v2, v3)` (`sigma_f > 0`, `v_i > 0`, including soft
  Stage-2 RMT risk), risk aversion `gamma > 0`, non-zero exposure vector `c ≠ 0` (e.g. market
  beta), and target exposure `beta_target` (e.g. dynamic beta lean `beta_t^*`).
  Decomposing `(w_beta, w_perp) := activeExtDecomp3 ...` and `w* := w_beta + w_perp`:
  1. **Exact Target Exposure & Overlay Neutrality**: `c' * w_beta = beta_target`,
     `c' * w_perp = 0`, and `c' * w* = beta_target`.
  2. **Exact `Sigma_r`-Orthogonality & Pythagorean Risk**:
     `w_beta' * Sigma_r * w_perp = 0` and `Var(w*) = Var(w_beta) + Var(w_perp)`.
  3. **Global Constrained KKT Optimality**: For EVERY portfolio `w` satisfying
     `c' * w = beta_target`,
     `U(w*) - U(w) = (gamma / 2) * (w - w*)' * Sigma_r * (w - w*) ≥ 0`,
     hence `U(w) ≤ U(w*)`.
-/
theorem thm7a_active_extension_kkt_cov_orthogonality
    (b1 b2 b3 sigma_f v1 v2 v3 gamma c1 c2 c3 beta_target m1 m2 m3 w1 w2 w3 : F)
    (hsf : 0 < sigma_f) (hv1 : 0 < v1) (hv2 : 0 < v2) (hv3 : 0 < v3)
    (hgamma : 0 < gamma)
    (hc_nz : c1 ≠ 0 ∨ c2 ≠ 0 ∨ c3 ≠ 0)
    (h_feas : c1 * w1 + c2 * w2 + c3 * w3 = beta_target) :
    let ((wb1, wb2, wb3), (wp1, wp2, wp3)) :=
      activeExtDecomp3 b1 b2 b3 sigma_f v1 v2 v3 gamma c1 c2 c3 beta_target m1 m2 m3
    let ws1 := wb1 + wp1; let ws2 := wb2 + wp2; let ws3 := wb3 + wp3
    (c1 * wb1 + c2 * wb2 + c3 * wb3 = beta_target)
    ∧ (c1 * wp1 + c2 * wp2 + c3 * wp3 = 0)
    ∧ (c1 * ws1 + c2 * ws2 + c3 * ws3 = beta_target)
    ∧ (factorPortCov3 b1 b2 b3 sigma_f v1 v2 v3 wb1 wb2 wb3 wp1 wp2 wp3 = 0)
    ∧ (factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 ws1 ws2 ws3 =
        factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 wb1 wb2 wb3
        + factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 wp1 wp2 wp3)
    ∧ (activeExtUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma m1 m2 m3 ws1 ws2 ws3
        - activeExtUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma m1 m2 m3 w1 w2 w3 =
        (gamma / 2) * factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 (w1 - ws1) (w2 - ws2) (w3 - ws3))
    ∧ (activeExtUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma m1 m2 m3 w1 w2 w3 ≤
        activeExtUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma m1 m2 m3 ws1 ws2 ws3) := by
  have h_su := thm2a_woodbury_precision_exact_inverse b1 b2 b3 sigma_f v1 v2 v3 c1 c2 c3 hsf hv1 hv2 hv3
  have h_sz := thm2a_woodbury_precision_exact_inverse b1 b2 b3 sigma_f v1 v2 v3 m1 m2 m3 hsf hv1 hv2 hv3
  dsimp [activeExtDecomp3]
  rcases hu : woodburySolve3 b1 b2 b3 sigma_f v1 v2 v3 c1 c2 c3 with ⟨u1, u2, u3⟩
  rcases hz : woodburySolve3 b1 b2 b3 sigma_f v1 v2 v3 m1 m2 m3 with ⟨z1, z2, z3⟩
  rw [hu] at h_su
  rw [hz] at h_sz
  dsimp [factorCovMul3] at h_su h_sz
  dsimp
  have hu1 : b1 * sigma_f * (b1 * u1 + b2 * u2 + b3 * u3) + v1 * u1 = c1 := by grind
  have hu2 : b2 * sigma_f * (b1 * u1 + b2 * u2 + b3 * u3) + v2 * u2 = c2 := by grind
  have hu3 : b3 * sigma_f * (b1 * u1 + b2 * u2 + b3 * u3) + v3 * u3 = c3 := by grind
  have hz1 : b1 * sigma_f * (b1 * z1 + b2 * z2 + b3 * z3) + v1 * z1 = m1 := by grind
  have hz2 : b2 * sigma_f * (b1 * z1 + b2 * z2 + b3 * z3) + v2 * z2 = m2 := by grind
  have hz3 : b3 * sigma_f * (b1 * z1 + b2 * z2 + b3 * z3) + v3 * z3 = m3 := by grind
  clear hu hz h_su h_sz
  have hu_nz : u1 ≠ 0 ∨ u2 ≠ 0 ∨ u3 ≠ 0 := by
    by_cases h1 : u1 = 0
    · by_cases h2 : u2 = 0
      · by_cases h3 : u3 = 0
        · exfalso
          cases hc_nz with
          | inl hc1 => apply hc1; grind
          | inr hc23 =>
            cases hc23 with
            | inl hc2 => apply hc2; grind
            | inr hc3 => apply hc3; grind
        · exact Or.inr (Or.inr h3)
      · exact Or.inr (Or.inl h2)
    · exact Or.inl h1
  have h_sc_eq :
      c1 * u1 + c2 * u2 + c3 * u3 =
      ((b1 * u1 + b2 * u2 + b3 * u3) * (b1 * u1 + b2 * u2 + b3 * u3)) * sigma_f
      + (v1 * (u1 * u1) + v2 * (u2 * u2) + v3 * (u3 * u3)) := by
    grind
  have h_sc_pos : 0 < c1 * u1 + c2 * u2 + c3 * u3 := by
    have h_f_nn : 0 ≤ ((b1 * u1 + b2 * u2 + b3 * u3) * (b1 * u1 + b2 * u2 + b3 * u3)) * sigma_f :=
      mul_nonneg_of_nonneg (sq_nonneg _) (by grind)
    have hv1_nn : 0 ≤ v1 * (u1 * u1) := mul_nonneg_of_nonneg (by grind) (sq_nonneg _)
    have hv2_nn : 0 ≤ v2 * (u2 * u2) := mul_nonneg_of_nonneg (by grind) (sq_nonneg _)
    have hv3_nn : 0 ≤ v3 * (u3 * u3) := mul_nonneg_of_nonneg (by grind) (sq_nonneg _)
    have h_id_pos : 0 < v1 * (u1 * u1) + v2 * (u2 * u2) + v3 * (u3 * u3) := by
      cases hu_nz with
      | inl h1 =>
        have hp : 0 < v1 * (u1 * u1) := mul_pos_of_pos hv1 (sq_pos_of_ne_zero h1)
        grind
      | inr h23 =>
        cases h23 with
        | inl h2 =>
          have hp : 0 < v2 * (u2 * u2) := mul_pos_of_pos hv2 (sq_pos_of_ne_zero h2)
          grind
        | inr h3 =>
          have hp : 0 < v3 * (u3 * u3) := mul_pos_of_pos hv3 (sq_pos_of_ne_zero h3)
          grind
    grind
  clear h_sc_eq hu_nz
  have h01 : (0 : F) < 1 := OrderedRing.zero_lt_one
  have h2_pos : (0 : F) < 2 := by grind
  have hg2_pos : 0 < gamma / 2 := div_pos_of_pos hgamma h2_pos
  generalize hsc_def : c1 * u1 + c2 * u2 + c3 * u3 = sc
  rw [hsc_def] at h_sc_pos
  generalize hkb_def : beta_target / sc = kb
  generalize hkp_def : (c1 * z1 + c2 * z2 + c3 * z3) / sc = kp
  have hkb_mul : kb * sc = beta_target := by
    rw [← hkb_def]
    exact div_mul_cancel_of_pos h_sc_pos
  have hkp_mul : kp * sc = c1 * z1 + c2 * z2 + c3 * z3 := by
    rw [← hkp_def]
    exact div_mul_cancel_of_pos h_sc_pos
  clear hkb_def hkp_def
  generalize hwb1 : kb * u1 = wb1
  generalize hwb2 : kb * u2 = wb2
  generalize hwb3 : kb * u3 = wb3
  generalize hwp1 : (z1 - kp * u1) / gamma = wp1
  generalize hwp2 : (z2 - kp * u2) / gamma = wp2
  generalize hwp3 : (z3 - kp * u3) / gamma = wp3
  have hwp1_g : gamma * wp1 = z1 - kp * u1 := by
    rw [← hwp1]
    exact mul_div_cancel_of_pos hgamma
  have hwp2_g : gamma * wp2 = z2 - kp * u2 := by
    rw [← hwp2]
    exact mul_div_cancel_of_pos hgamma
  have hwp3_g : gamma * wp3 = z3 - kp * u3 := by
    rw [← hwp3]
    exact mul_div_cancel_of_pos hgamma
  clear hwp1 hwp2 hwp3
  have h_cwb : c1 * wb1 + c2 * wb2 + c3 * wb3 = beta_target := by
    calc c1 * wb1 + c2 * wb2 + c3 * wb3
      _ = kb * (c1 * u1 + c2 * u2 + c3 * u3) := by rw [← hwb1, ← hwb2, ← hwb3]; grind
      _ = kb * sc := by rw [hsc_def]
      _ = beta_target := hkb_mul
  have h_cwp : c1 * wp1 + c2 * wp2 + c3 * wp3 = 0 := by
    have h_g_cwp : gamma * (c1 * wp1 + c2 * wp2 + c3 * wp3) = 0 := by
      calc gamma * (c1 * wp1 + c2 * wp2 + c3 * wp3)
        _ = c1 * (gamma * wp1) + c2 * (gamma * wp2) + c3 * (gamma * wp3) := by grind
        _ = (c1 * z1 + c2 * z2 + c3 * z3) - kp * (c1 * u1 + c2 * u2 + c3 * u3) := by
            rw [hwp1_g, hwp2_g, hwp3_g]; grind
        _ = (c1 * z1 + c2 * z2 + c3 * z3) - kp * sc := by rw [hsc_def]
        _ = 0 := by rw [hkp_mul]; grind
    by_cases h_nz : c1 * wp1 + c2 * wp2 + c3 * wp3 = 0
    · exact h_nz
    · exfalso
      by_cases h_gt : 0 < c1 * wp1 + c2 * wp2 + c3 * wp3
      · have hp : 0 < gamma * (c1 * wp1 + c2 * wp2 + c3 * wp3) := mul_pos_of_pos hgamma h_gt
        grind
      · have h_lt : 0 < -(c1 * wp1 + c2 * wp2 + c3 * wp3) := by grind
        have hp : 0 < gamma * (-(c1 * wp1 + c2 * wp2 + c3 * wp3)) := mul_pos_of_pos hgamma h_lt
        have heq : gamma * (-(c1 * wp1 + c2 * wp2 + c3 * wp3)) = 0 := by
          calc gamma * (-(c1 * wp1 + c2 * wp2 + c3 * wp3))
            _ = -(gamma * (c1 * wp1 + c2 * wp2 + c3 * wp3)) := by grind
            _ = 0 := by rw [h_g_cwp]; grind
        grind
  have h_cws : c1 * (wb1 + wp1) + c2 * (wb2 + wp2) + c3 * (wb3 + wp3) = beta_target := by
    calc c1 * (wb1 + wp1) + c2 * (wb2 + wp2) + c3 * (wb3 + wp3)
      _ = (c1 * wb1 + c2 * wb2 + c3 * wb3) + (c1 * wp1 + c2 * wp2 + c3 * wp3) := by grind
      _ = beta_target + 0 := by rw [h_cwb, h_cwp]
      _ = beta_target := by grind
  -- Sigma_r * w_beta = kb * c, hence w_beta' * Sigma_r * w_perp = kb * (c' * w_perp) = 0!
  have h_swb1 : b1 * sigma_f * (b1 * wb1 + b2 * wb2 + b3 * wb3) + v1 * wb1 = kb * c1 := by
    rw [← hwb1, ← hwb2, ← hwb3, ← hu1]; grind
  have h_swb2 : b2 * sigma_f * (b1 * wb1 + b2 * wb2 + b3 * wb3) + v2 * wb2 = kb * c2 := by
    rw [← hwb1, ← hwb2, ← hwb3, ← hu2]; grind
  have h_swb3 : b3 * sigma_f * (b1 * wb1 + b2 * wb2 + b3 * wb3) + v3 * wb3 = kb * c3 := by
    rw [← hwb1, ← hwb2, ← hwb3, ← hu3]; grind
  have h_orth : factorPortCov3 b1 b2 b3 sigma_f v1 v2 v3 wb1 wb2 wb3 wp1 wp2 wp3 = 0 := by
    dsimp [factorPortCov3]
    calc (b1 * wb1 + b2 * wb2 + b3 * wb3) * sigma_f * (b1 * wp1 + b2 * wp2 + b3 * wp3)
           + (v1 * wb1 * wp1 + v2 * wb2 * wp2 + v3 * wb3 * wp3)
      _ = wp1 * (b1 * sigma_f * (b1 * wb1 + b2 * wb2 + b3 * wb3) + v1 * wb1)
        + wp2 * (b2 * sigma_f * (b1 * wb1 + b2 * wb2 + b3 * wb3) + v2 * wb2)
        + wp3 * (b3 * sigma_f * (b1 * wb1 + b2 * wb2 + b3 * wb3) + v3 * wb3) := by grind
      _ = wp1 * (kb * c1) + wp2 * (kb * c2) + wp3 * (kb * c3) := by rw [h_swb1, h_swb2, h_swb3]
      _ = kb * (c1 * wp1 + c2 * wp2 + c3 * wp3) := by grind
      _ = kb * 0 := by rw [h_cwp]
      _ = 0 := by grind
  -- First-order KKT stationarity: gamma * Sigma_r * (wb + wp) = m + (gamma * kb - kp) * c
  have h_kkt1 :
      gamma * (b1 * sigma_f * (b1 * (wb1 + wp1) + b2 * (wb2 + wp2) + b3 * (wb3 + wp3)) + v1 * (wb1 + wp1)) =
      m1 + (gamma * kb - kp) * c1 := by
    calc gamma * (b1 * sigma_f * (b1 * (wb1 + wp1) + b2 * (wb2 + wp2) + b3 * (wb3 + wp3)) + v1 * (wb1 + wp1))
      _ = gamma * (b1 * sigma_f * (b1 * wb1 + b2 * wb2 + b3 * wb3) + v1 * wb1)
        + (b1 * sigma_f * (b1 * (gamma * wp1) + b2 * (gamma * wp2) + b3 * (gamma * wp3)) + v1 * (gamma * wp1)) := by grind
      _ = gamma * (kb * c1)
        + (b1 * sigma_f * (b1 * (z1 - kp * u1) + b2 * (z2 - kp * u2) + b3 * (z3 - kp * u3)) + v1 * (z1 - kp * u1)) := by
          rw [h_swb1, hwp1_g, hwp2_g, hwp3_g]
      _ = gamma * (kb * c1)
        + (b1 * sigma_f * (b1 * z1 + b2 * z2 + b3 * z3) + v1 * z1)
        - kp * (b1 * sigma_f * (b1 * u1 + b2 * u2 + b3 * u3) + v1 * u1) := by grind
      _ = gamma * (kb * c1) + m1 - kp * c1 := by rw [hz1, hu1]
      _ = m1 + (gamma * kb - kp) * c1 := by grind
  have h_kkt2 :
      gamma * (b2 * sigma_f * (b1 * (wb1 + wp1) + b2 * (wb2 + wp2) + b3 * (wb3 + wp3)) + v2 * (wb2 + wp2)) =
      m2 + (gamma * kb - kp) * c2 := by
    calc gamma * (b2 * sigma_f * (b1 * (wb1 + wp1) + b2 * (wb2 + wp2) + b3 * (wb3 + wp3)) + v2 * (wb2 + wp2))
      _ = gamma * (b2 * sigma_f * (b1 * wb1 + b2 * wb2 + b3 * wb3) + v2 * wb2)
        + (b2 * sigma_f * (b1 * (gamma * wp1) + b2 * (gamma * wp2) + b3 * (gamma * wp3)) + v2 * (gamma * wp2)) := by grind
      _ = gamma * (kb * c2)
        + (b2 * sigma_f * (b1 * (z1 - kp * u1) + b2 * (z2 - kp * u2) + b3 * (z3 - kp * u3)) + v2 * (z2 - kp * u2)) := by
          rw [h_swb2, hwp1_g, hwp2_g, hwp3_g]
      _ = gamma * (kb * c2)
        + (b2 * sigma_f * (b1 * z1 + b2 * z2 + b3 * z3) + v2 * z2)
        - kp * (b2 * sigma_f * (b1 * u1 + b2 * u2 + b3 * u3) + v2 * u2) := by grind
      _ = gamma * (kb * c2) + m2 - kp * c2 := by rw [hz2, hu2]
      _ = m2 + (gamma * kb - kp) * c2 := by grind
  have h_kkt3 :
      gamma * (b3 * sigma_f * (b1 * (wb1 + wp1) + b2 * (wb2 + wp2) + b3 * (wb3 + wp3)) + v3 * (wb3 + wp3)) =
      m3 + (gamma * kb - kp) * c3 := by
    calc gamma * (b3 * sigma_f * (b1 * (wb1 + wp1) + b2 * (wb2 + wp2) + b3 * (wb3 + wp3)) + v3 * (wb3 + wp3))
      _ = gamma * (b3 * sigma_f * (b1 * wb1 + b2 * wb2 + b3 * wb3) + v3 * wb3)
        + (b3 * sigma_f * (b1 * (gamma * wp1) + b2 * (gamma * wp2) + b3 * (gamma * wp3)) + v3 * (gamma * wp3)) := by grind
      _ = gamma * (kb * c3)
        + (b3 * sigma_f * (b1 * (z1 - kp * u1) + b2 * (z2 - kp * u2) + b3 * (z3 - kp * u3)) + v3 * (z3 - kp * u3)) := by
          rw [h_swb3, hwp1_g, hwp2_g, hwp3_g]
      _ = gamma * (kb * c3)
        + (b3 * sigma_f * (b1 * z1 + b2 * z2 + b3 * z3) + v3 * z3)
        - kp * (b3 * sigma_f * (b1 * u1 + b2 * u2 + b3 * u3) + v3 * u3) := by grind
      _ = gamma * (kb * c3) + m3 - kp * c3 := by rw [hz3, hu3]
      _ = m3 + (gamma * kb - kp) * c3 := by grind
  clear hu1 hu2 hu3 hz1 hz2 hz3 hwb1 hwb2 hwb3 hwp1_g hwp2_g hwp3_g hsc_def hkb_mul hkp_mul
  have h_pyth :
      factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 (wb1 + wp1) (wb2 + wp2) (wb3 + wp3) =
      factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 wb1 wb2 wb3
      + factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 wp1 wp2 wp3 := by
    dsimp [factorPortVar3]
    dsimp [factorPortCov3] at h_orth
    grind
  generalize hws1 : wb1 + wp1 = ws1
  generalize hws2 : wb2 + wp2 = ws2
  generalize hws3 : wb3 + wp3 = ws3
  rw [hws1, hws2, hws3] at h_cws h_kkt1 h_kkt2 h_kkt3 h_pyth
  clear hws1 hws2 hws3 h_swb1 h_swb2 h_swb3
  have h_quad :
      activeExtUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma m1 m2 m3 ws1 ws2 ws3
      - activeExtUtility3 b1 b2 b3 sigma_f v1 v2 v3 gamma m1 m2 m3 w1 w2 w3 =
      (gamma / 2) * factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 (w1 - ws1) (w2 - ws2) (w3 - ws3) := by
    dsimp [activeExtUtility3, factorPortVar3]
    grind
  have h_diff_var_nn :
      0 ≤ factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 (w1 - ws1) (w2 - ws2) (w3 - ws3) := by
    dsimp [factorPortVar3]
    have hf : 0 ≤ ((b1 * (w1 - ws1) + b2 * (w2 - ws2) + b3 * (w3 - ws3))
        * (b1 * (w1 - ws1) + b2 * (w2 - ws2) + b3 * (w3 - ws3))) * sigma_f :=
      mul_nonneg_of_nonneg (sq_nonneg _) (by grind)
    have h1 : 0 ≤ v1 * ((w1 - ws1) * (w1 - ws1)) := mul_nonneg_of_nonneg (by grind) (sq_nonneg _)
    have h2 : 0 ≤ v2 * ((w2 - ws2) * (w2 - ws2)) := mul_nonneg_of_nonneg (by grind) (sq_nonneg _)
    have h3 : 0 ≤ v3 * ((w3 - ws3) * (w3 - ws3)) := mul_nonneg_of_nonneg (by grind) (sq_nonneg _)
    grind
  have h_gap_nn :
      0 ≤ (gamma / 2) * factorPortVar3 b1 b2 b3 sigma_f v1 v2 v3 (w1 - ws1) (w2 - ws2) (w3 - ws3) :=
    mul_nonneg_of_nonneg (by grind) h_diff_var_nn
  refine ⟨h_cwb, h_cwp, h_cws, h_orth, h_pyth, h_quad, by grind⟩

/-- Second-order Itô / continuous-time geometric log-growth rate of two `Sigma_r`-orthogonal sleeves. -/
def orthoKellyLogGrowth (rf sr_beta sr_perp k_beta k_perp : F) : F :=
  rf + (k_beta * (sr_beta * sr_beta) + k_perp * (sr_perp * sr_perp))
     - (1 / 2) * ((k_beta * k_beta) * (sr_beta * sr_beta) + (k_perp * k_perp) * (sr_perp * sr_perp))

/--
  Theorem 7b (Two-Sleeve Fractional-Kelly Log-Growth Optimality & Half-Kelly `3/4` Capture):
  Because `w_beta' * Sigma_r * w_perp = 0` (Theorem 7a), the Dynamic Beta Core (`sr_beta`)
  and Zero-Beta Fundamental L/S Overlay (`sr_perp`) compound additively without cross-variance drag:
  1. **Unique Unconstrained Growth Maximum at `(k_beta, k_perp) = (1, 1)`**:
     `g(1, 1) - g(k_beta, k_perp) = (1/2)*(k_beta - 1)^2 * sr_beta^2 + (1/2)*(k_perp - 1)^2 * sr_perp^2 ≥ 0`.
  2. **Strictly Additive Growth Boost for Any `kappa ∈ (0, 2)`**:
     Whenever `sr_beta ≠ 0` and `sr_perp ≠ 0`, combining both sleeves strictly dominates
     both pure Dynamic Beta (`k_perp = 0`) and pure Market-Neutral L/S (`k_beta = 0`).
  3. **Half-Kelly `3/4` Efficiency**: Setting `(k_beta, k_perp) = (1/2, 1/2)` captures exact
     `3/4` of the full-Kelly excess geometric growth rate at `1/4` of full-Kelly variance.
-/
theorem thm7b_fractional_kelly_orthogonal_log_growth
    (rf sr_beta sr_perp k_beta k_perp kappa : F)
    (hsr_b : sr_beta ≠ 0) (hsr_p : sr_perp ≠ 0)
    (hk_low : 0 < kappa) (hk_high : kappa < 2) :
    (orthoKellyLogGrowth rf sr_beta sr_perp 1 1
      - orthoKellyLogGrowth rf sr_beta sr_perp k_beta k_perp =
      (1 / 2) * ((k_beta - 1) * (k_beta - 1)) * (sr_beta * sr_beta)
      + (1 / 2) * ((k_perp - 1) * (k_perp - 1)) * (sr_perp * sr_perp))
    ∧ (orthoKellyLogGrowth rf sr_beta sr_perp k_beta k_perp ≤
        orthoKellyLogGrowth rf sr_beta sr_perp 1 1)
    ∧ (orthoKellyLogGrowth rf sr_beta sr_perp kappa 0 <
        orthoKellyLogGrowth rf sr_beta sr_perp kappa kappa)
    ∧ (orthoKellyLogGrowth rf sr_beta sr_perp 0 kappa <
        orthoKellyLogGrowth rf sr_beta sr_perp kappa kappa)
    ∧ (orthoKellyLogGrowth rf sr_beta sr_perp (1 / 2) (1 / 2) - rf =
        (3 / 4) * (orthoKellyLogGrowth rf sr_beta sr_perp 1 1 - rf)) := by
  dsimp [orthoKellyLogGrowth]
  have h01 : (0 : F) < 1 := OrderedRing.zero_lt_one
  have h2_pos : (0 : F) < 2 := by grind
  have hhalf_pos : (0 : F) < 1 / 2 := div_pos_of_pos h01 h2_pos
  have h_srb_pos : 0 < sr_beta * sr_beta := sq_pos_of_ne_zero hsr_b
  have h_srp_pos : 0 < sr_perp * sr_perp := sq_pos_of_ne_zero hsr_p
  have h_t1_nn : 0 ≤ ((1 / 2) * ((k_beta - 1) * (k_beta - 1))) * (sr_beta * sr_beta) :=
    mul_nonneg_of_nonneg (mul_nonneg_of_nonneg (by grind) (sq_nonneg _)) (by grind)
  have h_t2_nn : 0 ≤ ((1 / 2) * ((k_perp - 1) * (k_perp - 1))) * (sr_perp * sr_perp) :=
    mul_nonneg_of_nonneg (mul_nonneg_of_nonneg (by grind) (sq_nonneg _)) (by grind)
  have hk_fac_pos : 0 < kappa * (2 - kappa) := mul_pos_of_pos hk_low (by grind)
  have hk_half_pos : 0 < (1 / 2) * (kappa * (2 - kappa)) := mul_pos_of_pos hhalf_pos hk_fac_pos
  have h_boost_p : 0 < ((1 / 2) * (kappa * (2 - kappa))) * (sr_perp * sr_perp) :=
    mul_pos_of_pos hk_half_pos h_srp_pos
  have h_boost_b : 0 < ((1 / 2) * (kappa * (2 - kappa))) * (sr_beta * sr_beta) :=
    mul_pos_of_pos hk_half_pos h_srb_pos
  refine ⟨by grind, by grind, by grind, by grind, by grind⟩

end OrderedFieldInfra

/-! ### Section 7: Concrete `Rat` Desk Witnesses (Proving Non-Vacuity of Hypotheses) -/

/--
  Witness 1 (HRT Note 1 Null-Space Portfolio vs. Factor Variance Floor):
  Historical returns `r_1 = (1, 0, -1)`, `r_2 = (0, 1, -1)` (`T = 2 < N = 3`) admit
  equal-weight portfolio `w = (1, 1, 1)` with `0` empirical sample variance, while
  1-factor market model (`B = (1, 1, 1)`, `Sigma_f = 4/100`, `v_i = 1/100`) predicts
  strictly positive variance `39/100 > 0`.
-/
theorem witness_hrt_note1_zero_empirical_vs_factor_floor :
    let w1 : Rat := 1; let w2 : Rat := 1; let w3 : Rat := 1
    ((1 / 2 : Rat) * (((w1 * 1 + w2 * 0 + w3 * (-1)) * (w1 * 1 + w2 * 0 + w3 * (-1)))
                    + ((w1 * 0 + w2 * 1 + w3 * (-1)) * (w1 * 0 + w2 * 1 + w3 * (-1)))) = 0)
    ∧ factorPortVar3 (1 : Rat) 1 1 (4 / 100) (1 / 100) (1 / 100) (1 / 100) w1 w2 w3 = 39 / 100 := by
  dsimp [factorPortVar3]
  grind

/--
  Witness 2 (Heteroskedastic Factor Leak of Euclidean Orthogonality vs. Exact GLS Neutrality):
  Let `B = (1, 1, 0)`, `Sigma_f = 1`, `v1 = 1` (low-vol stock), `v2 = 4` (high-vol stock).
  - Euclidean-orthogonal signal `mu_eps_ols = (1, -1, 0)` (`B' * mu_eps_ols = 0`) leaks
    nonzero net market beta `B' * Sigma_r^{-1} * mu_eps_ols = 1/3 ≠ 0`!
  - GLS-orthogonal signal `mu_eps_gls = (1, -4, 0)` (`1/1 + (-4)/4 = 0`) yields exact
    zero market beta `B' * Sigma_r^{-1} * mu_eps_gls = 0`!
-/
theorem witness_heteroskedastic_ols_leak_vs_gls_zero :
    let (wo1, wo2, wo3) := woodburySolve3 (1 : Rat) 1 0 1 1 4 1 1 (-1) 0
    let (wg1, wg2, wg3) := woodburySolve3 (1 : Rat) 1 0 1 1 4 1 1 (-4) 0
    (1 * wo1 + 1 * wo2 + 0 * wo3 = (1 / 3 : Rat))
    ∧ (1 * wg1 + 1 * wg2 + 0 * wg3 = (0 : Rat)) := by
  dsimp [woodburySolve3]
  grind

/--
  Witness 3 (2-Week `H = 10` Overlapping Return Marchenko-Pastur Spurious Spike Trap):
  For `N = 400` stocks over `T = 1600` daily bars (`q_iid = 1/4`, `sqrt_q = 1/2`),
  naive IID Marchenko-Pastur sets `lambda_+^{IID} = (1 + 1/2)^2 = 9/4 = 2.25`.
  Under `H = 9..16` overlapping multi-day horizon (`T_eff = 400`, `q_eff = 1`, `sqrt_q_eff = 1`),
  true noise upper edge rises to `lambda_+^{eff} = (1 + 1)^2 = 4.00` — an eigenvalue
  `lambda = 3.125` (`25/8`) looks like a strong factor under naive RMT (`2.25 < 3.125`)
  yet is 100% spurious correlation bulk (`3.125 < 4.00`)!
-/
theorem witness_2w_overlapping_mp_spurious_spike :
    mpUpperEdge (1 : Rat) (1 / 2) = 9 / 4
    ∧ mpUpperEdge (1 : Rat) 1 = 4
    ∧ mpUpperEdge (1 : Rat) (1 / 2) < (25 / 8 : Rat)
    ∧ (25 / 8 : Rat) < mpUpperEdge (1 : Rat) 1 := by
  dsimp [mpUpperEdge]
  have h1 : (25 / 8 : Rat) - (9 / 4 : Rat) = 7 / 8 := by grind
  have h2 : (4 : Rat) - (25 / 8 : Rat) = 7 / 8 := by grind
  have hp : (0 : Rat) < 7 / 8 := div_pos_of_pos (by grind) (by grind)
  refine ⟨by grind, by grind, by grind, by grind⟩

/--
  Witness 4 (Exact 3-4-5 Rotation RMT Unit-Diagonal Normalization -> HRT Factor Bridge):
  With `c = 3/5, s = 4/5` (`c^2 + s^2 = 1`), `lam1 = 50, lam_bulk = 25` (`om1 = 34, om2 = 41`
  or choosing rational-square diagonal `lam1 = 169, lam_bulk = 169`... better: pick
  `c = 3/5, s = 4/5, lam1 = 41, lam_bulk = 16`: `om1 = 41*(9/25) + 16*(16/25) = 625/25 = 25 = 5^2`!
  Wait: check `om2 = 41*(16/25) + 16*(9/25) = 800/25 = 32`; let's check `lam1 = 289, lam_bulk = 64`?
  Even simpler: `c = 1, s = 0` or Pythagorean `c = 3/5, s = 4/5, lam1 = 34, lam_bulk = 9` ->
  `om1 = (306+144)/25 = 18`; let's solve `9*lam1 + 16*lam_bulk = 25*r1^2` and `16*lam1 + 9*lam_bulk = 25*r2^2`!
  Subtracting: `7*(lam1 - lam_bulk) = 25*(r2^2 - r1^2)`. Pick `r1 = 4, r2 = 5` (`r2^2 - r1^2 = 9`, multiply by 7 -> `r1 = 28, r2 = 35`? No! Pick `r1 = 3, r2 = 4` -> `r2^2 - r1^2 = 7`!
  Then `lam1 - lam_bulk = 25`! And `9*lam1 + 16*(lam1 - 25) = 25*9 -> 25*lam1 - 400 = 225 -> 25*lam1 = 625 -> lam1 = 25`, wait `lam_bulk = 0`!
  Pick `r1 = 6, r2 = 8`? No, `r2^2 - r1^2 = 28 = 4*7`, so `lam1 - lam_bulk = 100`, `25*lam1 - 1600 = 25*36 = 900 -> 25*lam1 = 2500 -> lam1 = 100` (`lam_bulk = 0`).
  Aha! `9*lam1 + 16*lam_bulk = 25*r1^2` and `16*lam1 + 9*lam_bulk = 25*r2^2` -> `lam1 + lam_bulk = r1^2 + r2^2` and `7*(lam1 - lam_bulk) = 25*(r2^2 - r1^2)`.
  Need `25*(r2^2 - r1^2) < 7*(r1^2 + r2^2) ↔ 18*r2^2 < 32*r1^2 ↔ (r2/r1)^2 < 16/9 ↔ r2/r1 < 4/3`!
  Pick `r1 = 7, r2 = 8` (`8/7 < 4/3`, and `r2^2 - r1^2 = 64 - 49 = 15` — wait, need `7 | (r2^2 - r1^2)`!).
  Pick `r1 = 10, r2 = 11`: `121 - 100 = 21 = 3 * 7`! Check `11/10 < 4/3`: YES!
  Then `lam1 - lam_bulk = 25 * 3 = 75`, and `lam1 + lam_bulk = 100 + 121 = 221` ->
  `lam1 = 148`, `lam_bulk = 73`! Check:
  `om1 = 148*(9/25) + 73*(16/25) = (1332 + 1168)/25 = 2500/25 = 100 = 10^2`!
  `om2 = 148*(16/25) + 73*(9/25) = (2368 + 657)/25 = 3025/25 = 121 = 11^2`!
  Non-axis-aligned `(3/5, 4/5)` exact rational witness!)
-/
theorem witness_rmt_non_trivial_rotation_factor_bridge :
    let c : Rat := 3 / 5; let s : Rat := 4 / 5
    let lam1 : Rat := 148; let lam_bulk : Rat := 73
    let r1 : Rat := 10; let r2 : Rat := 11
    let s1 : Rat := 2; let s2 : Rat := 3
    (r1 * r1 = lam1 * (c * c) + lam_bulk * (s * s))
    ∧ (r2 * r2 = lam1 * (s * s) + lam_bulk * (c * c))
    ∧ (((s1 / r1) * (lam1 * (c * c) + lam_bulk * (s * s)) * (s1 / r1) =
        ((s1 * c / r1) * (s1 * c / r1)) * (lam1 - lam_bulk) +
        (s1 * s1) * lam_bulk / (lam1 * (c * c) + lam_bulk * (s * s)))) := by
  have h := thm5d_rmt_unit_diag_normalization_factor_bridge
    (3 / 5 : Rat) (4 / 5) 148 73 2 3 10 11
    (by grind) (by grind) (by grind) (by grind) (by grind) (by grind) (by grind)
    (by grind) (by grind)
  exact ⟨by grind, by grind, h.2.1⟩

/--
  Witness 5 (Personal-Account Active Extension `w* = w_beta + w_perp` & Half-Kelly Boost):
  3-asset market (`B = (1, 1, 1)`, `sigma_f = 1`, `v = (1, 2, 2)`, `gamma = 1`) with target
  dynamic market beta `beta_target = 4/5` (`0.80`) on `c = (1, 1, 1)` and expected excess
  returns `m = (3/10, 1/10, -1/10)`:
  - `w_beta` attains exact `4/5` beta while `w_perp` has exact `0` beta and exact `0`
    `Sigma_r`-covariance with `w_beta`.
  - Under Half-Kelly (`kappa = 1/2`) with `sr_beta = 3/5` (`0.60`) and `sr_perp = 6/5` (`1.20`),
    pure beta excess log-growth is `27/200` (`13.5%`), pure market-neutral L/S is `108/200`
    (`54.0%`), and the combined active extension compounds at `135/200` (`67.5%`).
-/
theorem witness_active_extension_beta_plus_ls_boost :
    let ((wb1, wb2, wb3), (wp1, wp2, wp3)) :=
      activeExtDecomp3 (1 : Rat) 1 1 1 1 2 2 1 1 1 1 (4 / 5) (3 / 10) (1 / 10) (-1 / 10)
    (wb1 + wb2 + wb3 = (4 / 5 : Rat))
    ∧ (wp1 + wp2 + wp3 = (0 : Rat))
    ∧ (factorPortCov3 (1 : Rat) 1 1 1 1 2 2 wb1 wb2 wb3 wp1 wp2 wp3 = 0)
    ∧ (orthoKellyLogGrowth (1 / 25 : Rat) (3 / 5) (6 / 5) (1 / 2) 0 - (1 / 25) = 27 / 200)
    ∧ (orthoKellyLogGrowth (1 / 25 : Rat) (3 / 5) (6 / 5) 0 (1 / 2) - (1 / 25) = 108 / 200)
    ∧ (orthoKellyLogGrowth (1 / 25 : Rat) (3 / 5) (6 / 5) (1 / 2) (1 / 2) - (1 / 25) = 135 / 200) := by
  dsimp [activeExtDecomp3, woodburySolve3, factorPortCov3, orthoKellyLogGrowth]
  grind

end LinearFactorRMTBlueprint

-- Axiom Hygiene Audit: Confirm zero `sorryAx` and zero custom axioms
#print axioms LinearFactorRMTBlueprint.thm1_empirical_nullspace_trap_vs_factor_floor
#print axioms LinearFactorRMTBlueprint.thm2a_woodbury_precision_exact_inverse
#print axioms LinearFactorRMTBlueprint.thm2b_gls_orthogonality_zero_factor_leak
#print axioms LinearFactorRMTBlueprint.thm2c_euclidean_orthogonality_heteroskedastic_leak
#print axioms LinearFactorRMTBlueprint.thm3a_sharpe_homogeneity_and_global_optimality
#print axioms LinearFactorRMTBlueprint.thm3b_hrt_parallel_orthogonal_sharpe_decomposition
#print axioms LinearFactorRMTBlueprint.thm3c_parallel_ceiling_vs_orthogonal_unbounded
#print axioms LinearFactorRMTBlueprint.thm4a_hrt_ex_post_4way_pnl_attribution
#print axioms LinearFactorRMTBlueprint.thm4b_factor_timing_covariance_and_drift_wedge
#print axioms LinearFactorRMTBlueprint.thm5a_marchenko_pastur_spectral_geometry
#print axioms LinearFactorRMTBlueprint.thm5b_overlapping_2w_horizon_inflates_spurious_mp_edge
#print axioms LinearFactorRMTBlueprint.thm5c_rmt_bulk_clipping_trace_and_pos_def
#print axioms LinearFactorRMTBlueprint.thm5d_rmt_unit_diag_normalization_factor_bridge
#print axioms LinearFactorRMTBlueprint.thm6a_turnover_penalized_2w_woodbury_optimality
#print axioms LinearFactorRMTBlueprint.thm6b_2w_horizon_purging_zero_overlap_iff
#print axioms LinearFactorRMTBlueprint.thm7a_active_extension_kkt_cov_orthogonality
#print axioms LinearFactorRMTBlueprint.thm7b_fractional_kelly_orthogonal_log_growth

