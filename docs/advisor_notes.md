# Advisor notes

A dated log of what was agreed in advisor meetings. Each entry records what was said, how it was
read, the open questions, and what changed in the plan as a result. The roadmap
([real_data_roadmap.md](real_data_roadmap.md)) is the plan itself. This file explains why it says
what it says.

---

## 2026-10-14

### What was said

1. **Add a 2MASS density field alongside SDSS.** Run the correlation with a 2MASS catalog as the
   density tracer, as well as with the Tempel SDSS groups.
2. **CF4 groups first, then individuals.** Do the correlation calculation with the CF4 *group*
   velocities first. After that, repeat it with the CF4 *individual* galaxies.
3. **Split the individuals by source.** Filter the individual galaxies by each distance source
   that CF4 combines, run each one on its own, and check that the results agree. Pay special
   attention to **6dFGS**, which may be the problematic one.
4. **Selection function for Malmquist bias.** Use selection functions to correct the velocities
   for Malmquist bias.

### How it is read (to confirm)

- "MASS2" in the meeting notes is taken to mean **2MASS**. Which 2MASS product is still open:
  - the 2MASS Redshift Survey galaxies (2MRS, Huchra et al. 2012). This was Nusser's (2017)
    density field, so 2MRS × CF4 groups is his setup with CF3 swapped for CF4.
  - a 2MRS group catalog, which would match the Tempel *groups* more closely.
  - Tully (2015) 2MASS K < 11.75 groups. CF4's group `Vcmb` is already averaged over these
    groups (see the `CF4_Groups.csv` column description).
- Why 2MASS and 6dF probably go together: 6dFGS observed only the southern sky, and the Tempel
  SDSS footprint is mostly northern. So 6dF peculiar velocities have almost no SDSS density field
  around them. A near all-sky 2MASS field is what makes a 6dF-only run possible.
- **Measured from `CF4_Groups.csv`:** the group table records which methods each group uses
  (`Nc`, `Nsn`, `Nfp`, `Ntf`, `Nsbfo`, `Nsbfi`, `DM_SNII`). 36,715 of the 38,057 groups (96%)
  use one method only (36,693 when SNII is counted as a method too). However, the FP column
  combines SDSS FP and 6dFGS FP. Telling those two
  apart needs the individual-galaxy table, or a sky split as a rough stand-in. At
  cz < 10,000 km/s, 1,845 FP groups are at δ < 0 and 1,351 at δ ≥ 0.

### Open questions

- ~~Which 2MASS catalog?~~ **Settled the same day:** the 2MRS K_s ≤ 11.75 galaxies Nusser
  used (`data/2MRS_K<11.75.txt`, 43,526 galaxies, audited in notebook 11 §9).
- Is 2MASS a **second, separate density field** compared with SDSS, or should the two be
  **combined** into one? The working assumption is separate.
- Which Malmquist correction: a per-object correction from each source's selection function,
  or modelling the bias in the mocks and fitting it forward? Homogeneous only, or inhomogeneous
  as well, using the density field?
- Where the CF4 individual-galaxy table comes from (EDD) and which source labels it carries.

### What changed in the roadmap

- Context: there are now two density fields (Tempel SDSS, 2MASS) and two velocity phases (A: CF4
  groups, B: CF4 individuals split by source).
- Stage 1 addendum: audit 2MASS and the CF4 individuals, and break CF4 down by method. This goes
  into notebook 11.
- Stages 2–4: build 2MASS samples, coordinates and randoms. Stage 4 now also covers the CF4
  per-source selection functions and the Malmquist correction, checked on MDPL2.
- Stage 6: both density fields with CF4 groups.
- New Stage 8B: CF4 individuals, source by source, with 6dF as the focus.
- Stages 9 and 12: the mocks and the robustness table take in the new axes.

### Follow-up, same day: what the 2MRS audit and the CF4 method split showed (notebook 11 §9–12)

- 2MRS matches its survey definition exactly (magnitude limit, latitude mask). Its heliocentric
  velocities agree with Tempel's galaxy by galaxy (median −0.4 km/s, 1.5 km/s scatter over 8,848
  `pgc` matches).
- With 2MRS as the density field, CF4 has **2.7× more velocity centers** at cz < 10,000
  (12,077 against 4,481 inside SDSS), including the whole 6dFGS sky.
- First look at 6dF: single-method FP groups in the south outside SDSS (a stand-in for 6dFGS)
  have median velocities about 400 km/s above the SDSS-like FP groups. The difference is
  **constant in cz, not a zero-point slope** (implied modulus offset −0.034 ± 0.027 mag). That
  fits a bulk flow seen from opposite sides of the sky as well as it fits a constant calibration
  offset. Medians cannot separate the two. Stage 8B's per-source ζ₁ can.

## 2026-11-04 (preparation, not a meeting)

### Open question for Adi: which Malmquist bias does he mean?

CF4's moduli are already partly corrected: SDSS FP through its PDF normalization (Tully+ 2023, p11),
6dFGS FP through the J < 13.38 normalization and morphology adjustments (p9–11), and TF through a
residual-bias polynomial (Kourkchi+ 2020, p16–19; whether CF4's published TF moduli are these
adjusted ones is still to be confirmed). A new correction on top could count the same bias twice.

Our positions are at redshift, as Nusser's were, so classic inhomogeneous Malmquist bias from placing
objects at their measured distance largely does not arise, except on the few-Mpc scales Nusser notes
(p5). What remains is:

- (a) selection bias at fixed cz;
- (b) lognormal bias, which our ln-ramp Watkins–Feldman u is designed to handle. Hoffman+ 2024 treat
  it with BGc instead.

**[2026-11-11] Audit done (roadmap Stage 4).** The TF clause above is resolved: CF4's main TF subsample
is the Kourkchi+ 2022 BTFR, not K20b. Its H I flux-bias correction is already in the moduli. SDSS FP,
6dFGS FP, BTFR and 2mtf carry their own corrections. The smaller subsamples (about 2% of our centers)
have none stated. New point for Adi: the BTFR correction uses each galaxy's observed velocity, so by
our estimate it damps real TF peculiar velocities by about 10–20% at 10,000 km/s.

Which of these does he want corrected, and does he want it beyond what is already in the moduli?
This narrows the 2026-10-14 question about the correction scheme. Reference for the taxonomy: Strauss
& Willick 1995.

### Decision for Adi: luminosity weighting

The flux limit leaves only luminous groups far away, so b_T depends on depth (Stage 4, Stage 7).
Should the tracers get luminosity weights, or is measuring b_T by depth enough? Weights would need
magnitudes from Tempel's full table, which we have not obtained.

## 2026-12-14 (decision, not a meeting): weights, normalization and depth

Decisions 1–3 of [draft_message_adi_decisions.md](draft_message_adi_decisions.md) are **final**.
Ofek took them on the evidence of notebook 18 (`notebooks/18_estimator_choices_mdpl2.ipynb`,
library `dvcorr.pipeline.estimator_choices`). They supersede that draft's recommendations, the
inverse-variance recommendation in the roadmap's "What the no-cz-cut decision changes downstream",
and the 2026-11-02 recommendation of cz < 10,000 as the M primary. The remaining decisions are in
[draft_message_adi_decisions_2.md](draft_message_adi_decisions_2.md).

**The evidence.** Notebook 18 used 48 MDPL2 mocks: 8 observers × 6 equal-area sky regions, with
CF4-like centers drawn to the real T sample's n(R) and velocity noise σ_u = 0.2 aH R (the real
median σ_u/cz is 0.23), over 200 noise draws. σ(A) is the error on the fitted dipole amplitude,
roughly the fractional error on fσ8. The mocks overlap, so the cosmic part is a lower bound. Every
option was scored on the same mocks and the same noise draws, so the *ranking* is the robust
result.

### Decision 1: weights. w = 1 for every velocity center

This is Nusser's weight, used at every depth and for both density fields.

| Weight (no cut) | σ(A) total | Noise part | Cosmic + shot | Weighted median R (h⁻¹ Mpc) |
| --- | --- | --- | --- | --- |
| w = 1 | **0.173** | 0.117 | 0.131 | 208 |
| FKP-like, σ_v = 2,000 km/s | 0.238 | 0.083 | 0.227 | 123 |
| FKP-like, σ_v = 8,000 km/s | 0.174 | 0.109 | 0.138 | 195 |
| inverse variance (σ* = 250 km/s) | 0.753 | 0.051 | 0.760 | 35 |

- **Why.** Inverse variance does cut the velocity noise (0.117 → 0.051). But it moves the weight to
  the nearby centers: the weighted median R falls from 208 to 35 h⁻¹ Mpc, and the cosmic variance
  of that small volume swamps the gain (0.131 → 0.760). The FKP-like family only approaches w = 1
  from above as σ_v grows, so no σ_v beats it. The draft's noise proxy (20.2 / 28.2 / 7.6 km/s)
  favored inverse variance because it left out cosmic variance, and cosmic variance turns out to be
  the term that decides.
- **What it removes.** There is no σ_v to tune. The `eDM = 0` calibrators need no special weighting
  rule, because they enter with w = 1 like every other center.

### Decision 2: normalization. A single ratio of sums for every estimator normalized by randoms

  ζ_b = Σ_α w_α u_α [Σ_{β∈b} μ_αβ − α_R Σ_{q∈b} μ_αq] / Σ_α w_α E_α,b,  with E_α,b = α_R Σ_{q∈b} 1

Here w_α = 1 (decision 1). The sums over all centers are taken first, and the division happens
once. This applies to ζ^V and to anything else whose expected count comes from randoms. ζ^M and the
group-centered ξ_Tu are normalized by realized pair counts and are not affected. In the full-sky
uniform limit E_α,b = n̄V_b for every center, and this reduces to Nusser's eq. 24.

- **Why.** It cannot be blown up by a center whose shell expects only a few neighbors. In notebook 18
  (12 masked mocks from 2 observers) it adds an error of 0.036 against the complete-field truth,
  compared with 0.042 per center. The per-center variant with E taken from the randoms themselves is
  biased by +0.052, the small-Poisson-denominator trap.
- **Known cost, measured.** The ratio of sums weights each center by E_α,b, which favors nearby
  centers and centers in dense parts of the field. Its total std(A) on the masked mocks was 0.228,
  against 0.142 per center (their complete-field truths: 0.211 against 0.121). The difference is the
  cosmic variance of the centers it favors, not normalization error. It partly undoes the depth that
  w = 1 keeps, so Stage 9's mocks should re-measure it at the real footprint before the freeze.
- **Consequence.** The linear-theory expectation is pair-weighted (weight E_α,b), so b_T is quoted
  as the pair-weighted effective bias for these weights (Stage 7).

### Decision 3: depth. The options stay open; start with no cut plus three cz shells

The cut is applied to the per-center sums after the estimator pass, so changing it later is cheap.
The first runs, for both T and M:

1. **No cut:** every velocity center. This is the primary for now.
2. **Three differential shells:** cz 0–10,000, 10,000–20,000 and 20,000–30,000 km/s.

| T-like mocks, w = 1 | σ(A) total | Noise part | Cosmic + shot |
| --- | --- | --- | --- |
| no cut | 0.173 | 0.117 | 0.131 |
| cz 0–10,000 | 0.454 | 0.102 | 0.448 |
| cz 10,000–20,000 | 0.259 | 0.171 | 0.196 |
| cz 20,000–30,000 | 0.246 | 0.191 | 0.159 |

- **Why.** Depth pays: the deepest shell on its own has a smaller error than Nusser's cz < 10,000,
  because volume reduces cosmic variance faster than the noisier velocities add noise. The shells
  also give the depth dependence directly. Each shell has its own z_eff, b_T and wide-angle term.
- **For the real T sample** (Stage 2 counts): 4,480 centers at cz < 10,000, 7,472 at
  10,000–20,000, and 14,350 beyond. The few centers beyond cz 30,000 (z = 0.1 is cz ≈ 29,980) enter
  only the no-cut run.
- **The 0–10,000 shell is the Nusser-like run:** his cut and his weight. For M it is also the run
  that compares like with like against T. For M the 20,000–30,000 shell is run but is not expected
  to constrain anything: 2MRS has only about 1,100 galaxies beyond cz 20,000.
- **Still open.** Which run is the headline for each field is fixed on mocks before any data fσ8
  (Stage 6, "Freeze before fitting").

### What changed in the roadmap

- "What the no-cz-cut decision changes downstream": the weights and mocks bullets are marked
  decided.
- Stage 5: weights and normalization are marked decided, and the prompt now asks for the ratio of
  sums only. The "written out and agreed" mission stays open, because writing the formula out is
  Stage 5's own work.
- Stage 6: the M depth mission is ticked. The weights amendment and the prompt now use w = 1 with
  no cut plus the three shells.
- Stage 9: the full-depth mock strategy is no longer optional, because w = 1 keeps the full depth.
  It is the first question in the second draft.
