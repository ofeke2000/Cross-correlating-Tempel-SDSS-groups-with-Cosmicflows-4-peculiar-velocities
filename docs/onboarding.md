# Onboarding: Nusser (2017), this project, and the decisions between them

*Maintained version, last updated 2026-12-03. A dated LaTeX snapshot for a first read is in
[onboarding_note/](onboarding_note/). Where the two disagree, this file is current.*

This is the entry point for someone who knows peculiar-velocity cosmology but has not worked on
this project. It says what Nusser (2017) measured and how, what we measure, where the two differ,
and which decisions those differences force. It is a map, not the plan. The plan, with every
measured number and its reasoning, is [real_data_roadmap.md](real_data_roadmap.md), and each
section below points to the part of it that holds the details.

**How to keep it current.** When a decision closes, move its block from §5.2 to the §5.1 table with
the date, and update §6. Nothing else here should need editing.

---

## 1. The project in one paragraph

Nusser (2017) correlated the radial peculiar velocity u of each Cosmicflows-3 object with the
dipole of the 2MRS galaxy density on a shell around it. In linear theory that dipole is proportional
to fσ8 · σ8g, and he obtained fσ8 = 0.40 ± 0.08. We repeat his measurement with **Cosmicflows-4**
velocities and two density fields: the **Tempel et al. (2017) SDSS group catalog** (new, northern
cap, deep) and **2MRS** (his own field, so a direct CF3 → CF4 update). The estimator was first
validated inside the MDPL2 simulation, where the answer is known. The real-data arm is now under
way. Three earlier analyses of the same SDSS FP velocities already give fσ8 at ±0.05–0.08, so the
honest framing of our result is a **consistency measurement with a different estimator and a
different density tracer**, not a tighter constraint
([roadmap § Prior work](real_data_roadmap.md#prior-work-on-the-same-data-and-what-is-new-here)).

---

## 2. What Nusser did (MNRAS 470, 445; `literature/1703.05324v2.pdf`)

**Data (§4, pp. 3–5).**

- Velocities: CF3 objects (groups and individual galaxies) with **cz < 10,000 km/s**, about 4,600 of
  them. u comes from the Watkins & Feldman-type prescription of Tully et al. (2016). The cut was
  chosen after talking to the observers. In his summary (p. 8) he says that including objects beyond
  it "failed to reach converging results".
- Density: 2MRS, K_s ≤ 11.75, about 45,000 galaxies, nearly all sky. Each galaxy is weighted by
  1/φ(r), the inverse of the selection function, and n̄ is the weighted count within R = 120 h⁻¹ Mpc
  (eq. 22).
- All objects are placed at their **redshift** positions, never at their distance-indicator
  distances. This avoids the spatial Malmquist bias that large distance errors cause (p. 5).
- Redshifts are in the **Local Group frame**. Relative to the CMB, the local flow is coherent
  (≈ 630 km/s for the LG, ≈ 270 km/s at 100 h⁻¹ Mpc). That coherence would make the redshift-space
  galaxy distribution spuriously inhomogeneous. The LG frame also removes a velocity component that
  is uncorrelated with the local density (p. 5–6).
- Every velocity object has **weight w = 1**. Inverse-variance weights would favour nearby objects
  heavily, and he argues that cosmic variance rather than velocity error dominates the uncertainty
  (p. 5, p. 8).

**Estimator (§4.3, p. 4).** For each velocity object α at **r**_α, with **y**_αβ = **r**_β − **r**_α
pointing from the velocity object to galaxy β, and μ_αβ the cosine between **y**_αβ and the line of
sight of α (eq. 26 writes μ = r̂_α · ŷ; the text under eq. 23 prints **r**_β, which agrees in the
distant-observer limit):

$$Q_\alpha(y_b) = \sum_{|y_{\alpha\beta}-y_b|<\Delta y} w_\beta\,\mu_{\alpha\beta}, \qquad
\zeta^V(y_b) = \frac{1}{N^v}\sum_\alpha \frac{Q_\alpha}{\bar n V_b}\,u_\alpha \quad \text{(eqs. 23–24)}$$

The mass-weighted variant ζ^M divides by n̄V_b(1 + δ_b) instead, the realized occupancy of the shell
(eq. 25). The bins are **7 h⁻¹ Mpc wide**, nine of them out to about 63 h⁻¹ Mpc. Infall onto
overdensities gives **ζ > 0** in this orientation.

**Theory (§3, pp. 2–3).** In linear theory the dipole is a Bessel-moment integral of P(k), scaling as
f · b. In redshift space a u–u term (∝ f²) adds to it (eq. 35). Our `dvcorr.theory` reproduces his
Fig. 1.

**Errors (§5–6, p. 6).**

- 100 "bootstrap" realizations, each perturbing every u by its own 1σ velocity error, give the
  observational part.
- 30 mock 2MRS catalogs from the DarkSky simulation (800 h⁻¹ Mpc box) give cosmic variance and
  shot noise. The observers are MW-like halos, and the velocity objects are subsampled to CF3's
  radial distribution. No velocity errors are added to the mocks.
- The total covariance is the sum of the mock and bootstrap covariances.

**Results (§6, pp. 6–7).**

- The null hypothesis of zero correlation is rejected: χ² = 38.67 for ζ^V and 34.85 for ζ^M on
  9 dof, which is 4.35σ and 4σ.
- ΛCDM is consistent with the data (χ² = 14.97 and 11.13).
- Growth rate: fitting the mock templates on the **7 points at r > 15 h⁻¹ Mpc** gives
  **fσ8 = 0.40 ± 0.08 (ζ^V)** and 0.32 ± 0.07 (ζ^M).
- With σ8g = 0.93 ± 0.05 for 2MRS in real space, β = 0.43 ± 0.09 and 0.34 ± 0.08.
- §6.3–7 (3D velocities, Wiener filter) are a preliminary extension that we do not reproduce
  (roadmap Stage 13, stretch).

---

## 3. What we do

The same statistic, ζ (velocity-centered shell dipole), on a 2 × 2 grid:

| | Velocities: CF4 **groups** (Phase A) | CF4 **individuals, one run per source** (Phase B) |
| --- | --- | --- |
| Density **T** = Tempel SDSS groups | primary, new | Stage 8B |
| Density **M** = 2MRS K ≤ 11.75 (Nusser's field) | the like-for-like CF3 → CF4 update | the only way to test 6dFGS (south) |

Phase B exists because CF4 combines distance indicators (SDSS FP, 6dFGS FP, TF, SNIa, SBF, …) that
each have their own zero point and selection. If the sources agree on ζ₁(r), the combined result is
trustworthy. Adi's prime suspect is 6dF
([advisor notes, 2026-10-14](advisor_notes.md#2026-10-14)).

Alongside ζ we also have the **group-centered** ξ_Tu,1. It carries the same two-point information
with the pair reversed (a Tempel group at the center, CF4 velocities around it). The methodological
note (`literature/tempel_cf4_velocity_correlations.pdf`, §1) is built on it. Which of the two is the
thesis result is an open decision (§5.2, O4).

**What is new compared with prior work:**

- Nusser's estimator on CF4 and on these velocities.
- A density field of FoF *groups*, one count per group with the fingers of god collapsed, rather
  than galaxies.
- CF4's per-source split.

---

## 4. Nusser against us, row by row

**Same** = we follow him. **By choice** = we could follow him but don't. **By necessity** = the
data force the change.

| Axis | Nusser 2017 | This project | Kind |
| --- | --- | --- | --- |
| Statistic | ζ^V (and ζ^M), velocity-centered | ζ^V; ξ_Tu,1 group-centered as cross-check | same (+ added) |
| Velocity catalog | CF3, ~4,600 objects | CF4 groups (Phase A), then individuals by source (Phase B) | by necessity (newer data) |
| u definition | Watkins–Feldman-type (Tully+ 2016) | EDD `Vpec` ramp with ln restored; EDD's published `Vpwf` uses log₁₀ where ln is meant | by necessity |
| Depth of velocity centers | cz < 10,000 km/s | **T: no cut** (26,302 centers, median cz 21,120, median σ_u 4,430 km/s). M: open | by choice |
| Density tracer | 2MRS galaxies | Tempel FoF groups (T) and 2MRS (M) | by choice |
| Footprint | nearly all-sky (ZoA excluded) | T: SDSS northern cap, ≈ 7,600 deg². M: as Nusser | by necessity for T |
| Density selection | 1/φ(r) weight per galaxy, n̄ from R < 120 | **random catalogs** (angular mask × n(s)); expected shell counts from randoms | by necessity (mask matters for T) |
| Positions | redshift space | redshift space | same |
| Frame | **LG** | **CMB** (LG as a robustness run) | by choice |
| Weights on velocity centers | w = 1 | **open**: w = 1 is noise-dominated at full depth | forced by the depth choice |
| Normalization | n̄V_b, the same for every center | **open**: expected count from randoms, per center or as a ratio of sums | by necessity (mask, flux limit) |
| Binning | 7 h⁻¹ Mpc linear, 9 bins to ~63 | log, ratio √2, 0.5 → 64 h⁻¹ Mpc (15 shells); fit range still to be set (Stage 10) | by choice |
| Tracer bias | one b (σ8g = 0.93 for 2MRS) | b_T changes with depth (flux limit); pair-weighted effective bias | by necessity |
| Observational errors | 100-draw bootstrap of u | bootstrap kept for display; **mocks carry the velocity errors** | by necessity at full depth |
| Cosmic variance | 30 DarkSky mocks, no velocity errors | MDPL2 (1000 h⁻¹ Mpc) observers; full-depth strategy open | by necessity |
| Malmquist | handled by placing objects at redshift | same, plus an open question on selection bias at fixed cz | advisor request |
| Velocity–velocity Ψ∥/Ψ⊥ | not used | in the README, not in the roadmap (open) | — |

---

## 5. The decisions

### 5.1 Already decided

| Decision | Date | Why | Where |
| --- | --- | --- | --- |
| No cz cut on the T velocity centers; cz < 10,000 kept as a variant | 2026-10-18 | depth buys ~27× the volume, so less cosmic variance | roadmap Stage 2 |
| u = EDD `Vpec` ramp with the natural log restored | 2026-10-18 | EDD's `Vpwf` uses log₁₀ where Watkins & Feldman use ln. Still **to confirm with the CF4/EDD maintainers** before a thesis quotes it | roadmap Stage 1 |
| T density sample: every Tempel group and singleton, once each (one row per `IDg`) | 2026-10-15 | the closest analogue of Nusser's all-galaxy field; richness cuts are later splits | roadmap Stage 2 |
| M density field = Nusser's own 2MRS K ≤ 11.75 galaxies | 2026-10-14 | makes M × CF4 groups a direct CF3 → CF4 update | advisor notes 10-14 |
| CF4 groups first (Phase A), individuals by source after (Phase B) | 2026-10-14 | advisor's order | advisor notes 10-14 |
| Positions in redshift space only, never at distance-indicator distances | frozen | as Nusser: avoids spatial Malmquist bias | `conventions.py` |
| CMB is the primary frame; LG is a Stage 12 robustness run | 2026-12-01 | all three catalogs already agree in one CMB system; LG would mean rebuilding every position from heliocentric values | roadmap Stage 3 |
| The small CF4 − Tempel `Vhel` offset (−2.5 to −14 km/s) is accepted without finding its cause | 2026-12-01 | far below the velocity error; a Stage 12 injection test confirms it | roadmap Stage 3 |
| Density selection through randoms, not 1/φ weights | working choice | T's angular mask matters; 2MRS was nearly full-sky | roadmap Stage 4 |

### 5.2 Open

The first three are coupled, and all three are meant to be **chosen on mocks before the first
look at data**. They are written up for Adi in
[draft_message_adi_decisions.md](draft_message_adi_decisions.md), and
`notebooks/18_estimator_choices_mdpl2.ipynb` scores each option in MDPL2 against the noise-free truth.

**O1. Weights on the velocity centers.**

- *Arises from:* dropping the cz cut. Nusser's w = 1 suits a shallow sample where every σ_u is
  similar. Ours runs from a few hundred km/s to ~7,000 km/s.
- *The numbers* (velocity-noise part of the error only, T sample):
  - With w = 1, adding the deep centers makes it *worse*: 20.2 → 28.2 km/s.
  - With inverse variance it is ~7.6 km/s, but the weighted median cz drops to 2,821 km/s, so the
    full sample turns back into a local one.
  - 81 calibrator groups in the T sample (228 in all of CF4) have eDM = 0. Under inverse variance
    they would get the maximum weight.
- *Options:* (a) w = 1; (b) w = 1/(σ_u² + σ*²); (c) FKP-like w = 1/(σ_u² + σ_v²), with σ_v standing
  for the velocity signal variance and tuned on mocks to minimize the total error.
- *Lean:* (c) as primary, with (a) plus cz < 10,000 as the Nusser-like comparison.

**O2. Normalization on the masked sky.**

- *Arises from:* the mask and the flux limit. In the box, eq. 24's n̄V_b is the same for every
  center. On the sky the expected count in each shell comes from the randoms and varies strongly
  from center to center. It is small for deep centers, near the z = 0.1 edge, and in inner shells.
  9,473 of the 26,302 centers lie within 64 h⁻¹ Mpc of the edge.
- *Options:*
  - (a) **Per center:** divide each center by its own expected count, then average. This is the
    literal eq. 24, but thin shells give noisy ratios.
  - (b) **Ratio of sums:** Σ w u (μ-sum) / Σ w (expected count). Robust, but the effective weight
    becomes w × expected count, which adds its own depth weighting and gives a pair-weighted b f.
- *Lean:* (b), with the effective weight stated so that b_T is pair-weighted the same way. Both
  reduce to eq. 24 in the uniform limit, to be checked on the masked-MDPL2 bridge test (Stage 5).

**O3. Depth cuts.**

- *Arises from:* the same no-cut decision, now weighed against mocks and comparability.
- *For T:* no cut / cz < 20,000 (11,952 centers, away from the edge) / cz < 10,000 (4,480,
  Nusser's).
- *For M:* without a cut, 38% of its centers lie beyond cz 20,000, where 2MRS has only ~1,100
  galaxies.
- *Lean:*
  - T: no cut, but only with O1(c), falling back to cz < 20,000 if the mocks show the deep centers
    don't reduce the total error.
  - M: cz < 10,000 (12,077 centers).
  - A common cz < 10,000, w = 1 run of both fields as the like-for-like comparison.

**O4. Which statistic is the thesis result, and is Ψ∥/Ψ⊥ in scope?**

- *Arises from:* Nusser is velocity-centered; the README and the methodological note name the
  group-centered ξ_Tu,1 as primary.
- *Lean:* ζ as primary, because Nusser's numbers, mock procedure and fσ8 fit all exist for it, and
  its window needs only density randoms. ξ_Tu,1 then serves as the sign-gated cross-check. If ξ_Tu,1
  were primary, it would need velocity-tracer randoms (Stage 4B) before the first data run.
- Ψ∥/Ψ⊥: out of scope unless Adi wants them, since CF4 velocity–velocity analyses already exist.
- [roadmap § The advisor's plan, "Scope against the README"](real_data_roadmap.md#the-advisors-plan-two-density-fields-two-velocity-phases)

**O5. Mock strategy at full depth.**

- *Arises from:* depth. At cz < 10,000 a mock needs a ~165 h⁻¹ Mpc sphere, and 27 independent ones
  fit in MDPL2. At full depth the reach is ~370 h⁻¹ Mpc, so only a handful fit.
- *Options:*
  - (a) a shallower primary cut;
  - (b) overlapping or rotated observers, with the number of effectively independent ones measured;
  - (c) Howlett's 2,048 SDSS PV mocks (to check first: do they carry a usable galaxy field?);
  - (d) a larger simulation.
- *Lean:* decide together with O1, try (c) first, fall back to (b). (roadmap Stage 9)

**O6. Malmquist bias: which one, and whether to correct it at all.**

- *Arises from:* Adi's request (2026-10-14).
- Because positions are in redshift space (as Nusser's were), the classical distance-space bias
  does not enter the pair geometry. What remains is selection bias on the distance estimate at
  fixed cz.
- CF4's sources already carry their own corrections, so a second correction could count the same
  bias twice.
- *Lean:* run the MDPL2 test (true u against selection-biased u, measuring the shift in ζ₁ against
  the error bar) and correct only if the shift is not small. The scheme (per object or
  forward-modelled) is Adi's call. (roadmap Stage 4B)

**O7. The bias of the density tracer.**

- *Arises from:* the flux limit. Tempel's groups at 50 and at 250 h⁻¹ Mpc are different halos, so
  b_T depends on depth. Nusser had one b for 2MRS.
- *Questions:*
  - Luminosity weights (they would need magnitudes from Tempel's full table), or b_T measured in
    depth slices?
  - Is σ8g real-space or redshift-space?
- *Lean:* b_T(s) in depth slices plus a pair-weighted effective bias, measured with a projected
  statistic (w_p) so that f drops out. (roadmap Stage 7, advisor notes 11-04)

**O8. 2MRS: a separate field or combined with Tempel?**

- Working assumption: separate.

**O9. 6dF.**

- Phase B, after Stage 4B. A first look found southern FP groups ~400 km/s above SDSS-like ones,
  constant in cz. That fits a bulk flow seen from opposite sides of the sky as well as a calibration
  offset. Only the per-source ζ₁ can separate the two. (advisor notes 10-14, roadmap Stage 8B)

Later, not yet urgent: the fitted range for fσ8 (Nusser's r > 15 on our log bins) and how
the covariance is assembled (roadmap Stages 10–11).

---

## 6. Where we are (2026-12-03)

- **Simulation arm: done.** Estimators, sign gates, linear theory (Nusser Fig. 1 reproduced),
  redshift-space and frame comparisons, robustness and bias, all in MDPL2.
- **Real data:**
  - Stage 1 (catalog audit), Stage 2 (analysis samples) and Stage 3 (one redshift-space coordinate
    system) are done.
  - **Stage 4 (randoms for T and M) is current.** Stage 4B (velocity selection, Malmquist) runs in
    parallel.
  - Stage 5 moves the estimator to the masked sky, and Stage 6 is the first data measurement.
- The three coupled decisions O1–O3 are being tested in MDPL2 (notebook 18) and are about to go to
  Adi.

| Nusser figure | Ours | Status |
| --- | --- | --- |
| Fig. 1, theory | `intuition/nusser_dipole_real_and_redshift_space.ipynb` | done |
| Fig. 2 top, data + mocks | Stages 6, 8, 9 | to do |
| χ² against null and ΛCDM | Stage 10 | to do |
| Fig. 3, fσ8 and β | Stage 11 | to do |
| Fig. 4, v–δ in mocks | machinery done | — |
| Fig. 2 bottom, 5–7 (Wiener filter) | Stage 13 | stretch |

---

## 7. Two sign traps to know before reading any of our plots

1. **The orientation sets the sign of the dipole.**
   - Nusser centers on the velocity object, so infall gives **ζ₁ > 0**.
   - The group-centered ξ_Tu,1 puts the group at the center (pair vector **r** = s_V − s_T,
     μ = n̂_T · r̂), so the same infall gives **ξ_Tu,1 < 0**.
   - The two differ by (−1)^ℓ. That factor is applied explicitly when comparing, never absorbed into
     an estimator.
   - Every dipole sign quoted anywhere in the project should say which orientation it is in.
2. **Where the sign of u lives.**
   - In the code, a velocity center's shell is expanded about its direction of *motion*,
     ẑ = sign(u) n̂_V, and weighted by the speed |u|. This is the same as Nusser's u · μ.
   - Putting the sign in both the axis and the weight cancels the statistic.
   - A side effect: the velocity-centered monopole sits near ⟨|u|⟩, not near zero.

Two normalizations are never mixed: ζ^V divides by the *expected* occupancy, ζ^M by the *realized*
one, and ζ^M is lower by (1 + ξ). A measurement of one is never compared with a prediction of the
other.

---

## 8. Reading order

1. **Nusser 2017** (`literature/1703.05324v2.pdf`): §4.3 and eqs. 23–25 (p. 4), the frame and
   weighting choices (p. 5), §5–6 and Figs. 2–3 (pp. 6–7), the summary (p. 8). §3's theory
   (pp. 2–3) only as needed.
2. **The methodological note** (`literature/tempel_cf4_velocity_correlations.pdf`): §1 (centering
   and signs), §3 (Tempel groups as a density field), §5–7 (the observable, the pair estimator,
   the monopole), §9 (errors and covariance).
3. **This file, §5**, then [draft_message_adi_decisions.md](draft_message_adi_decisions.md) for
   the numbers behind O1–O3.
4. **The roadmap** ([real_data_roadmap.md](real_data_roadmap.md)): the introduction (up to Stage 1),
   then the current stage. [advisor_notes.md](advisor_notes.md) records what Adi said and why
   the plan says what it says.
5. The code is indexed in [architecture.md](architecture.md), for when you need it.
