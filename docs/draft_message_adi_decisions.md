# Draft: three decisions for Adi (2026-12-01)

> **Status, 2026-12-14: decided.** w = 1; a single ratio-of-sums normalization; no cz cut plus the
> cz 0–10k / 10–20k / 20–30k shells, with the depth options kept open. The record and the
> notebook 18 numbers are in [advisor_notes.md](advisor_notes.md) (2026-12-14). The leanings below
> are superseded. The remaining decisions are in
> [draft_message_adi_decisions_2.md](draft_message_adi_decisions_2.md).

*Draft for Ofek to edit before sending. Numbers are measured on the Stage 2 T velocity sample
(26,302 CF4 groups inside the Tempel footprint) unless marked otherwise.*

---

Hi Adi,

Before I move Nusser's estimator from the box to the sky (the next coding stage), I need your view
on three linked choices: how to **weight** the velocity centers, how to **normalize** the estimator,
and where to **cut in depth**. All three change what the estimator computes, so I'd like to fix them
before writing it. I describe each below, with the options and what I lean towards.

One reminder of the setup: Tempel's density field reaches z = 0.1, and in October we decided to keep
CF4 centers at every depth, not only Nusser's cz < 10,000 km/s. That gives 26,302 centers instead of
4,480, but the added centers are deep and noisy: median cz 21,120 km/s, median σ_u 4,430 km/s.

## 1. Weights for the velocity centers

**The dilemma, in brief:** the deep centers add volume but are very noisy. With equal weights they
make the velocity noise worse, and with inverse-variance weights they almost stop contributing.

**In detail:** Nusser used w = 1, which is reasonable for a shallow sample where every σ_u is
similar. Ours runs from σ_u of a few hundred km/s nearby to about 7,000 km/s at the edge. As a rough
guide I computed the velocity-noise part of the error: the noise on the weighted mean of u from the
σ_u values alone. This leaves out density shot noise and cosmic variance, and those are exactly the
parts that depth reduces.

| cz cut (km/s) | Centers | Median σ_u | Noise, w = 1 | Noise, inverse variance | N_eff, inverse variance |
| --- | --- | --- | --- | --- | --- |
| < 10,000 | 4,480 | 1,297 | 20.2 | 7.9 | 1,145 |
| < 15,000 | 7,695 | 1,726 | 22.5 | 7.7 | 1,358 |
| < 20,000 | 11,952 | 2,371 | 25.4 | 7.7 | 1,496 |
| none | 26,302 | 4,429 | 28.2 | 7.6 | 1,694 |

(Noise in km/s. Inverse variance means w = 1/(σ_u² + σ*²) with σ* = 250 km/s.)

Two things stand out:

- With **w = 1**, adding the deep centers makes the velocity noise *worse* (20 → 28 km/s), because
  98.5% of the noise variance comes from the centers beyond cz 10,000.
- With **inverse variance** the noise is about 2.5× smaller, but the deep centers hardly count. The
  weighted median cz is 2,821 km/s, against 21,120 unweighted. 81% of the weight sits below
  cz 10,000 and only 6% beyond 20,000. In practice it turns the full sample back into a local one,
  which defeats the reason we dropped the cut. Also, the 81 calibrator groups with eDM = 0 (median
  cz 562) have no σ_u, so they get the maximum weight. Together they carry 12% of all the weight.

So neither simple choice gives what we want: the extra volume, without its noise swamping the
signal.

**The choices:**

- **(a) w = 1 (Nusser's choice).**
  *Brief:* every center counts equally.
  *In detail:* simple, unbiased, and directly comparable to Nusser. The deep centers dominate the
  noise, so it makes sense only together with a depth cut (decision 3). With no cut it gives the
  noisiest velocity term of all the options.
- **(b) Inverse variance, w = 1/(σ_u² + σ*²).**
  *Brief:* weight by measurement precision.
  *In detail:* optimal if measurement noise were the only error. It is not, because nearby the error
  is dominated by cosmic variance in a small volume. Effectively it measures the dipole around
  cz ≈ 3,000 km/s, in the small near part of the SDSS cap. It also needs a rule for the 81
  calibrators (drop them, or give them an error).
- **(c) An FKP-like weight, w = 1/(σ_u² + σ_v²), with σ_v chosen on mocks.**
  *Brief:* inverse variance, with a floor that stands for the cosmic-variance "noise" of each
  velocity.
  *In detail:* this is the peculiar-velocity analogue of FKP weighting. σ_v represents the velocity
  signal variance, a few hundred km/s or more, rather than the small-scale σ* = 250 km/s. A larger
  σ_v moves the weighting from (b) towards (a). The best value is the one that minimizes the total
  error (cosmic variance included), so it is found on MDPL2 mocks and not guessed.

**What I lean towards:** (c) as primary, with σ_v tuned on mocks before looking at the data.
(a) together with cz < 10,000 would be the Nusser-like comparison run. I no longer think plain
inverse variance (b) should be the primary; the depth numbers above are why.

## 2. Normalization of the estimator

**The dilemma, in brief:** do we normalize each center by its own expected neighbor count and then
average the centers, or sum over all centers first and divide once?

**In detail:** In the box your eq. 24 divides each center's μ-sum by n̄V_b. That is the same for
every center, so the two orders are identical. On the sky the expected count of each shell comes
from the randoms and differs a lot from center to center: it is small for deep centers, near the
z = 0.1 edge, and for the inner shells. The masked estimator is

  ζ_b = Σ_α w_α u_α [Σ_β∈b μ_αβ − α_R Σ_q∈b μ_αq] / (normalization),

and the question is what goes into the denominator.

**The choices:**

- **(a) Per center:** divide each center by its own expected count α_R Σ_q∈b 1, then take the
  weighted mean over centers.
  *Brief:* the literal sky version of eq. 24.
  *In detail:* each center's dipole is an occupancy-normalized number, so every center gets the
  weight we chose in decision 1 and nothing else. But a center with a thin shell (an expected count
  of a few) gives a very noisy ratio, and in a flux-limited sample there are many such centers. With
  9,473 of the 26,302 centers within 64 h⁻¹ Mpc of the edge, a few thin shells could dominate the
  scatter. The linear-theory expectation is a center-weighted mean of b(s) f.
- **(b) Ratio of sums:** Σ_α w_α u_α (μ-sum)_α / Σ_α w_α (expected count)_α.
  *Brief:* add up numerators and denominators over all centers, then divide once.
  *In detail:* it cannot blow up on a thin shell, because a center's contribution scales with its
  expected count. The price is that the effective weight becomes w_α × (expected count)_α, which
  favors centers in dense, nearby parts of the field on top of the weights from decision 1. The
  expectation is then a pair-weighted b f, which ties directly to the "effective bias" we need to
  measure anyway (b_T changes with depth because of the flux limit).

In both cases, the full-sky uniform limit reduces exactly to eq. 24. I will check that on the
masked MDPL2 "bridge" test before using either on data.

**What I lean towards:** (b), the ratio of sums, for robustness, with the effective weight stated
explicitly so that the bias b_T is pair-weighted in the same way. It has to be chosen together with
decision 1, because (b) adds its own depth weighting on top of w_α.

## 3. Depth cuts

**The dilemma, in brief:** depth buys volume (about 27× more than cz < 10,000) and so less cosmic
variance. But it costs velocity noise, comparability with your 2017 result, and the number of
independent mocks that fit in MDPL2.

**In detail:** Three things depend on the depth:

- **Noise** (decision 1).
- **Mocks.** At cz < 10,000 a mock needs a sphere of about 165 h⁻¹ Mpc, and 27 independent ones fit
  in the 1,000 h⁻¹ Mpc MDPL2 box. At full depth the reach is about 305 + 64 ≈ 370 h⁻¹ Mpc, so only a
  handful of independent SDSS-shaped cones fit. The covariance would then need overlapping or
  rotated observers, or external mocks (Howlett's 2,048 SDSS PV mocks are already downloaded, but I
  haven't yet checked that they carry a usable galaxy field).
- **The 2MRS field.** For the 2MRS density field, 38% of the CF4 centers in its mask lie beyond
  cz 20,000, where 2MRS has only about 1,100 galaxies. So that field effectively has a natural depth
  limit.

**The choices:**

- **(a) No cut for T (the current decision).**
  *Brief:* use all 26,302 centers to z = 0.1.
  *In detail:* the most volume, and the most new information compared with your 2017 paper. It only
  pays off with a weighting that lets the deep centers contribute (decision 1c), and the mocks are
  the hard part.
- **(b) cz < 10,000 for both T and 2MRS.**
  *Brief:* Nusser's sample, 4,480 centers for T and 12,077 for 2MRS.
  *In detail:* clean, directly comparable with your fσ8 = 0.40 ± 0.08, 27 independent mocks, and the
  one place where T and 2MRS can be compared like for like. But it throws away most of what the
  Tempel field adds.
- **(c) An intermediate cut, cz < 20,000.**
  *Brief:* 11,952 centers, away from the z = 0.1 edge.
  *In detail:* it avoids the edge zone where outer shells are incomplete and σ_u is largest, and it
  keeps about 2.7× Nusser's center count. Mocks are still few (reach about 197 + 64 ≈ 260 h⁻¹ Mpc).

**What I lean towards:** no cut for T as the primary, but only with weights chosen on mocks
(1c). cz < 10,000 for 2MRS as its primary. A common cz < 10,000 run of both fields with w = 1 as
the Nusser-like comparison. If the mocks show that the deep centers do not improve the total error,
I would fall back to (c).

## The order I'd suggest

Decisions 1 and 3 are coupled, because with inverse-variance weights the cut hardly matters. All
three should ideally be chosen on mocks before the first look at data. The full mocks only come
later, so my plan is: agree the options now, run a small MDPL2 test of the weights (total error
against σ_v) while I build the sky estimator, and freeze the choice before the first data run.

Does this order make sense to you, and do you have a preference on any of the three?

Thanks,
Ofek

---

*Notes for Ofek (not part of the message):*

- *The noise column is a proxy: the noise of a weighted mean of u from σ_u alone. It is not the
  dipole error. It ignores density shot noise and cosmic variance, which favor depth. Say so if Adi
  asks.*
- *This revises the handoff's rough 22 / 25 / 18 to 20.2 / 28.2 / 7.6 on the real σ_u. The handoff's
  "inverse variance as primary" recommendation does not survive the weighted-median-cz finding.*
- *The 81 calibrators: CF4_Groups.csv gives them `eDM_av = 0.1`. That is one option for giving them
  an error rather than dropping them.*
