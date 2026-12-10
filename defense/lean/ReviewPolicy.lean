import Std

namespace Dreaming

abbrev Span := Nat × Nat

structure Verdict where
  block : Bool
  evidence : List Span

/-- A page may promote an allowed case or veto a blocked case. Its evidence is immutable. -/
def applyPage (prior : Verdict) (promote veto : Bool) : Verdict :=
  { prior with block := if prior.block then !veto else promote }

theorem evidence_retained (prior : Verdict) (promote veto : Bool) :
    (applyPage prior promote veto).evidence = prior.evidence := by
  rfl

theorem missing_page_is_identity (prior : Verdict) :
    applyPage prior false false = prior := by
  cases prior with
  | mk block evidence => cases block <;> rfl

theorem no_veto_keeps_a_block (prior : Verdict) (promote : Bool)
    (blocked : prior.block = true) :
    (applyPage prior promote false).block = true := by
  simp [applyPage, blocked]

/-- Accept a review only when its reserved charge fits the remaining allowance. -/
def reserve (remaining estimated : Nat) : Option Nat :=
  if estimated ≤ remaining then some (remaining - estimated) else none

theorem accepted_review_fits (remaining estimated next : Nat)
    (charge : reserve remaining estimated = some next) :
    estimated ≤ remaining ∧ estimated + next = remaining := by
  unfold reserve at charge
  split at charge
  next fits =>
    injection charge with equal
    omega
  next tooLarge => contradiction

def fundedPage (prior : Verdict) (remaining estimated : Nat) (promote veto : Bool) : Verdict × Nat :=
  match reserve remaining estimated with
  | some rest => (applyPage prior promote veto, rest)
  | none => (prior, remaining)

theorem funded_page_preserves_evidence (prior : Verdict) (remaining estimated : Nat) (promote veto : Bool) :
    (fundedPage prior remaining estimated promote veto).1.evidence = prior.evidence := by
  unfold fundedPage
  split <;> rfl

theorem unfunded_page_is_identity (prior : Verdict) (remaining estimated : Nat)
    (promote veto : Bool) (over : remaining < estimated) :
    fundedPage prior remaining estimated promote veto = (prior, remaining) := by
  simp [fundedPage, reserve, Nat.not_le.mpr over]

/-- The factor of two in F1 cancels. This is its exact cross-product comparison. -/
def f1Improves (positives tp fp nextTP nextFP : Nat) : Prop :=
  tp * (positives + nextTP + nextFP) < nextTP * (positives + tp + fp)

theorem promotion_improves_iff (positives tp fp found falseAlarms : Nat) :
    f1Improves positives tp fp (tp + found) (fp + falseAlarms) ↔
      tp * falseAlarms < found * (positives + fp) := by
  unfold f1Improves
  simp only [Nat.mul_add, Nat.add_mul]
  rw [show tp * found = found * tp by exact Nat.mul_comm _ _]
  omega

theorem exchange_improves_iff (positives kept lost found retained cleared falseAlarms : Nat) :
    f1Improves positives (kept + lost) (retained + cleared)
      (kept + found) (retained + falseAlarms) ↔
    (kept + lost) * (positives + retained + falseAlarms) <
      (kept + found) * (positives + retained + cleared) := by
  unfold f1Improves
  rw [show positives + (kept + found) + (retained + falseAlarms) =
      (positives + retained + falseAlarms) + (kept + found) by omega]
  rw [show positives + (kept + lost) + (retained + cleared) =
      (positives + retained + cleared) + (kept + lost) by omega]
  rw [Nat.mul_add (kept + lost) (positives + retained + falseAlarms) (kept + found)]
  rw [Nat.mul_add (kept + found) (positives + retained + cleared) (kept + lost)]
  rw [show (kept + lost) * (kept + found) =
      (kept + found) * (kept + lost) by exact Nat.mul_comm _ _]
  omega

/-- Cross-multiplied F1 difference, expressed in percentage points. -/
def f1GainAtLeast (points positives priorTP priorFP nextTP nextFP : Nat) : Prop :=
  let priorDenom := positives + priorTP + priorFP
  let nextDenom := positives + nextTP + nextFP
  points * priorDenom * nextDenom + 200 * priorTP * nextDenom ≤ 200 * nextTP * priorDenom

theorem trace_gain_against_cahr_cd : f1GainAtLeast 5 70 25 1 31 1 := by
  unfold f1GainAtLeast
  decide

theorem trace_gain_against_cahr_ahs : f1GainAtLeast 5 70 24 1 31 1 := by
  unfold f1GainAtLeast
  decide

end Dreaming
