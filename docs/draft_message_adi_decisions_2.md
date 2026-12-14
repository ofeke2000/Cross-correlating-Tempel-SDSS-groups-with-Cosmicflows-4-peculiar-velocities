# Draft 2: the remaining decisions for Adi (2026-12-14)

*Draft for Ofek to edit before sending. It follows
[draft_message_adi_decisions.md](draft_message_adi_decisions.md), whose three decisions are now
taken (record in [advisor_notes.md](advisor_notes.md), 2026-12-14). The questions are ordered by how
soon they block work. Section 6 lists what was decided without Adi, so he can object.*

---

Hi Adi,

Following up on weights, normalization and depth: I tested all three on MDPL2 mocks and have settled
them (summary at the end, in case you disagree with any). Five decisions are left that I'd like your
view on. They are ordered by how soon they block me. The first one matters most now.

## 1. How to get a covariance at full depth (blocks the mocks, and so any fσ8)

**The dilemma, in brief:** the sample now runs to z = 0.1 with equal weights, and at that depth only
a handful of independent SDSS-sized survey volumes fit in MDPL2.

**In detail:** with w = 1 and no depth cut, the effective depth stays large: the weighted median
distance of the centers is about 208 h⁻¹ Mpc. A mock needs a sphere of about 305 + 64 ≈ 370 h⁻¹ Mpc,
so the 1,000 h⁻¹ Mpc box holds only a few independent ones. At cz < 10,000 it would hold about 27,
your 2017 number. My weights test used 8 observers × 6 sky regions = 48 mocks, and those overlap, so
its cosmic-variance numbers are lower bounds. That was fine for ranking options against each other,
but it is not fine for a covariance.

**The choices:**

- **(a) A shallower primary cut (cz < 10,000 or 15,000), with full depth as a variant.**
  *Brief:* enough independent mocks, less volume.
  *In detail:* on the mocks the error on the dipole amplitude is 0.454 at cz < 10,000, against
  0.173 with no cut. A shallow primary gives up most of the precision that depth buys.
- **(b) Overlapping or rotated observers in MDPL2, with the effective number of independent
  mocks measured.**
  *Brief:* reuse the box, and count honestly.
  *In detail:* the covariance from overlapping mocks is correlated. The effective number would be
  measured from the scatter across observer spacings, and the Hartlap factor applied with that
  number rather than with the mock count.
- **(c) Howlett et al. (2022)'s 2,048 SDSS peculiar-velocity mocks.**
  *Brief:* many independent, selection-matched SDSS mocks, if they carry a density field we can use.
  *In detail:* they are downloaded (10.6 GB) but not unpacked. They are built for the SDSS FP
  sample, so they cover the T × SDSS-FP part, not all of CF4. The open question is whether they
  include a full galaxy field I can turn into Tempel-like groups.
- **(d) A larger simulation** (a box of a few Gpc with halo velocities).

**What I lean towards:** check (c) first, because it costs only unpacking. If it lacks a usable
density field, use (b), with the effective number of independent mocks measured. The cz 0–10,000
shell run keeps 27 truly independent MDPL2 spheres, as in your paper. Is a covariance from
overlapping MDPL2 observers acceptable to you, or would you want (c) or (d)?

## 2. Which statistic is the thesis result (decides whether the velocity selection blocks the first measurement)

**The dilemma, in brief:** the project README names the group-centered ξ_Tu,1 as the primary
target. The pipeline I am building delivers your velocity-centered ζ, with ξ_Tu as a cross-check.

**In detail:** the two contain the same physics and differ by (−1)^ℓ in orientation. But they need
different inputs on the sky:

- ζ is normalized by the expected count from the density randoms. It needs only the survey
  description of the groups, which I am building now.
- ξ_Tu is normalized by the realized pair count. Its window comes from how the *velocity* tracers
  are distributed around each group, so it needs the CF4 selection function. That function is the
  slower, less certain part of the plan, the same work as the Malmquist question (decision 3). If
  ξ_Tu is primary, the first measurement waits for it.

Two smaller scope questions ride along:

- the Górski velocity–velocity functions Ψ∥/Ψ⊥ from CF4–CF4 pairs, which the README lists but no
  stage plans;
- your §7 Wiener-filter comparison, which I'd leave out unless you want it.

**What I lean towards:** ζ as the thesis result, with ξ_Tu,1 as the sign-checked cross-check.
Ψ∥/Ψ⊥ and the Wiener-filter comparison out of scope, since CF4 velocity–velocity statistics are
already published (Courtois et al. 2023). Do you agree, or is the group-centered version the point
of the project for you?

## 3. Malmquist bias: what, if anything, to correct (blocks the source-by-source CF4 runs)

**The dilemma, in brief:** CF4's distance moduli already carry corrections for their own selection
biases. A second correction on top could count the same bias twice.

**In detail:** I went through each CF4 source:

- SDSS FP, 6dFGS FP and the TF sample (the Kourkchi et al. 2022 baryonic TF relation) each carry
  their own selection correction. The small subsamples without a stated correction are about 2% of
  our centers.
- Our positions are at redshift, as yours were, so the classical inhomogeneous Malmquist bias from
  placing objects at their measured distance mostly does not arise, except on the few-Mpc scales of
  our inner shells.
- What remains is selection bias at fixed cz, and the lognormal bias, which the Watkins–Feldman
  velocity estimator is built to handle.
- One new point: the TF correction uses each galaxy's observed velocity, so by my estimate it damps
  real TF peculiar velocities by about 10–20% at 10,000 km/s. That is a bias in the *signal*, not
  just in the noise.

**The choices:**

- **(a) No further correction, unless an MDPL2 test shows a shift that is not small.** The test:
  give mock halos log-normal distance errors at each source's scatter, apply each source's
  selection, and compare ζ₁ on true and on biased velocities.
- **(b) A per-object correction** from each source's selection function, either homogeneous or
  inhomogeneous (using the density field).
- **(c) A forward model:** put the selection and the bias into the mocks and fit through them,
  without correcting the data.

**What I lean towards:** (a) first. If a correction is needed, (c), because the mocks have to carry
the selection anyway. Which bias did you have in mind in October? And should the TF damping be
corrected, or only quoted as a systematic?

## 4. The bias of the density tracer (blocks turning the dipole into fσ8)

**The dilemma, in brief:** Tempel's groups are flux-limited, so the groups at 250 h⁻¹ Mpc are more
luminous and more biased than those at 50. One number b_T does not describe the sample.

**In detail:** with the depth shells, I can measure b_T in each shell and quote, for each run, the
effective bias that the estimator actually weights. With the ratio-of-sums normalization, that is a
pair-weighted bias. Two choices remain:

- **How to measure b_T.**
  - (a) A projected correlation function w_p: real space, so f does not enter.
  - (b) Counts in spheres, as in your §5: redshift space, so the Kaiser factor b² + 2bf/3 + f²/5
    brings f back in and needs an iteration.
  - (c) A joint fit of ξ_TT and ζ.

  I lean to (a) as primary, with (c) as a later variant.
- **Luminosity weights on the tracers.** Weights would make the tracer population more uniform with
  depth, but they need magnitudes from Tempel's full table, which I don't have. The alternative is
  to accept that b_T changes with depth and measure it per shell. I lean to measuring per shell.

Is w_p acceptable to you as the bias measurement, or do you prefer staying with your
counts-in-spheres approach for direct comparability?

## 5. 2MRS and SDSS: two fields or one? (a confirmation)

Since October I have treated the 2MRS galaxies (your density field) and the Tempel SDSS groups as
**two separate density fields**, each correlated with CF4 on its own and compared as ζ₁/b. Combining
them into one field would mix two different biases and two different selections inside the SDSS
cap. Unless you want them combined, I'll keep them separate. The 0–10,000 shell is where T and M
compare like for like.

## 6. What I have decided (tell me if you disagree)

- **Weights: w = 1 for every velocity center.** On 48 paired MDPL2 mocks with CF4-like errors, the
  error on the dipole amplitude is 0.173 for w = 1, against 0.753 for inverse variance. Inverse
  variance cuts the velocity noise, but it moves the effective depth from about 208 to 35 h⁻¹ Mpc,
  and the cosmic variance of that small volume dominates. An FKP-like weight approaches w = 1 as
  σ_v grows and never beats it.
- **Normalization: one ratio of sums** (Σ over centers of u × μ-sum, divided by Σ of the expected
  counts), for everything normalized by randoms. It cannot be dominated by a center with a nearly
  empty shell. It reduces to your eq. 24 in the uniform full-sky limit.
- **Depth: options kept open.** First runs with no cut and in three shells, cz 0–10,000,
  10,000–20,000 and 20,000–30,000. On the mocks the deepest shell alone (0.246) beats cz < 10,000
  (0.454). The 0–10,000 shell with w = 1 is the run that compares directly with your 2017 result.
- **Frame: CMB primary**, with the LG frame as a robustness run. Both catalogs used the same
  additive CMB correction, so their published CMB-frame redshifts are used as they are.
- **The small CF4 − Tempel heliocentric redshift offset** (−2.5 to −14 km/s depending on the sample)
  is recorded as known and unexplained. Its effect on positions is ≤ 0.11 h⁻¹ Mpc, and a radial-offset
  injection test in the robustness suite will bound its effect on the dipole.

Thanks,
Ofek

---

*Notes for Ofek (not part of the message):*

- *Where each question lives in the roadmap: Q1 Stage 9 (options a–d); Q2 "Scope against the README"
  in the introduction; Q3 Stage 4B "Open questions for Adi" and advisor notes 2026-10-14 and 11-04;
  Q4 Stage 7, and advisor notes 11-04 "luminosity weighting"; Q5 advisor notes 2026-10-14 open
  questions. When Adi answers, record it as a dated entry in `advisor_notes.md` and mark each of
  those places decided.*
- *The ratio-of-sums cost (your decision, not raised with Adi above): on notebook 18's masked mocks
  its total std(A) was 0.228 against 0.142 per center. The extra is cosmic variance from weighting
  centers by their expected count, not normalization error. It is from 12 masked mocks of 2
  observers, so re-measure it in the Stage 9 mocks before the freeze. If Adi raises it, that is the
  number.*
- *The CF4 log-base question (Stage 1: does CF4 eq. 10's "log" mean ln?) still needs confirming with
  the EDD maintainers before a thesis quotes it. It is not a question for Adi, but he may know who to
  ask.*
- *Q1 numbers (0.454 / 0.173) assume overlapping mocks, so they are lower bounds on the absolute
  error. The ratio between them is the robust part.*
