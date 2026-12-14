# Roadmap: from MDPL2 to Nusser (2017) on Tempel × CF4

## Context

The simulation arm is done. The estimators, sign gates, theory (Nusser Fig. 1), the redshift-space
and frame comparisons, robustness and bias are all in `dvcorr`. The real catalogs are already in
`data/` (`CF4_Groups.csv`, `CF4_Groups_Velocities.csv`, `SDSS_Tempel.csv`); Stage 1 added the loader
(`dvcorr.pipeline.real_catalogs`). Ofek wants a guided map from "load the data" to "every figure and number in
Nusser (2017) redone with Tempel groups as the density field and CF4 as the velocities." The map
should be built **one stage at a time**, and each stage should say what a correct result looks
like, so a wrong plot is caught when it is made.

**How to use it:** build it one stage at a time. Start each stage by pasting that stage's
prompt into a new Claude Code session, and move on only when its **Done when** line holds.

Every stage has the same parts:

- **What this stage is for:** the goal in plain words.
- **Do / Expect / Plots:** the work and the intuition checks.
- **Done when:** the exit condition before you move on.
- **Prompt to start it:** paste-ready.

Numbers marked *(measured)* came from a read-only pass over the files on 2026-10-11. Numbers marked
*(measured 10-14)* came from the same kind of pass on 2026-10-14.

**Advisor update (2026-10-14).** The scope now covers two density fields and two velocity phases,
plus a Malmquist-bias correction. See [advisor_notes.md](advisor_notes.md) for what was said, how it
was read, and the questions still open. The next section sets out the plan. Every stage below
marks what it adds with **[2026-10-14]**.

**Review update (2026-11-10).** The roadmap was read through the eyes of a professor, and the plan
was corrected where it had not kept up with its own decisions, above all the 2026-10-18 decision to
drop the cz cut. Every addition or change is marked **[2026-11-10]**. No measured number, result,
lesson, plot or ticked mission was changed. Where the plan changed, the new text says what it
supersedes.

| Where | What changed |
| --- | --- |
| Introduction | Three new pieces: the scope against the README (which statistic is the thesis result); what the no-cz-cut decision changes downstream (weights, mocks, bootstrap); prior work on the same data and what is new here |
| Stage 1 | The log₁₀ finding is confirmed with the CF4/EDD maintainers before a thesis quotes it |
| Stage 3 | Recommendation: close Check 2 on the Stage 12 radial-offset injection, without finding the offset's cause |
| Stage 4 / **4B (new)** | Split. Stage 4 is the density randoms for T and M and gates Stages 5 and 6. Stage 4B is velocity selection and Malmquist bias, runs in parallel and gates Stage 8B: the MDPL2 test first, a correction only if the shift is not small. Randoms from the data's own n(s) suppress line-of-sight modes, so the mocks repeat the same procedure |
| Stage 5 | The estimator takes weights; the agreed normalization covers per-center against ratio of sums; the bridge test measures the radial-integral-constraint suppression; notebook 13 → 15 |
| Stage 6 | z_eff stated; Malmquist on/off conditional on Stage 4B; choices frozen on mocks before any data fσ8; notebook 14 → 16 |
| Stage 7 | b_T depends on depth: depth slices or a volume-limited sample, a pair-weighted effective bias, real- or redshift-space σ8g stated |
| Stage 8 | "Bootstrap bars below cosmic variance" holds only for the cz < 10,000 variant; the bootstrap becomes display bars and a cross-check |
| Stage 8B | Gated by Stage 4B; one template amplitude A_k per source is the primary statistic; the two Stage 3 redshift questions become optional; notebook 15 → 17 |
| Stage 9 | "27 spheres" holds only for cz < 10,000; full-depth mock strategy is a decision; mocks carry the velocity errors and build their randoms from their own n(s) |
| Stage 10 | One accounting of velocity noise; Hartlap factors stated; fitted vector r > 15; no shell below ~3 h⁻¹ Mpc in any covariance; jackknife over sky patches |
| Stage 11 | Fixed covariance at the fiducial model as primary; fσ8(z_eff) quoted; the prior SDSS-PV and CF4 values become comparison targets |
| Stage 12 | Per-source zero-point variant; one general radial-offset δu(cz) injection replaces the CF4 redshift-offset one; variants judged by the mock scatter of the difference |
| Stage 13 | Out of scope unless Adi asks for it |

---

## The advisor's plan: two density fields, two velocity phases

| Axis | Options | Order |
| --- | --- | --- |
| Density tracer | **T** = Tempel SDSS groups (≈ 7,600 deg², north) · **M** = 2MRS K ≤ 11.75 galaxies, Nusser's own catalog (`data/2MRS_K<11.75.txt`, near all-sky, ZoA excluded) | both, run separately |
| Velocity tracer | **Phase A** = CF4 groups (38,057) · **Phase B** = CF4 individual galaxies, **one run per source** (SDSS FP, 6dFGS FP, TF, SNIa, SBF, …) | A all the way through Stage 8 first, then B (Stage 8B) |
| Velocity bias | Malmquist bias corrected with a selection function for each velocity sample (Stage 4; **[2026-11-10]** now Stage 4B, with a correction only if the MDPL2 test shows the shift is not small) | before any Phase B comparison |

- **Why 2MASS:** it was Nusser's own density field (2MRS). So **M × CF4 groups** is his
  measurement with CF3 swapped for CF4, a direct comparison. It also covers the southern sky, where
  6dFGS lives and where SDSS has almost no coverage. A 6dF-only run needs M.
- **Why split by source:** CF4 combines distance indicators that each have their own zero point,
  scatter and selection. If the sources agree on ζ₁(r), the combined result can be trusted. If one
  source disagrees, the advisor's prime suspect is 6dF, and that source is either dropped or
  corrected.
- **Measured 10-14 (`CF4_Groups.csv` method counts, all / cz < 10,000):** FP 27,697 / 3,196;
  TF 10,187 / 8,919; SNIa 945 / 554; SBF (optical + IR) 235 / 235; SNII 94; calibrators 337. 96%
  of groups (36,693, counting SNII) use a single method, so the *groups* already split almost
  cleanly by method.
  However, `Nfp` combines SDSS FP and 6dFGS FP. At cz < 10,000, 1,845 FP groups are at δ < 0 and
  1,351 at δ ≥ 0. Separating the two cleanly needs Phase B's individual table.

**[2026-11-10] Scope against the README. Decision for you and Adi.** The README names the
group-centered ξ_Tu,1 as the primary target, plus Ψ∥/Ψ⊥ from CF4–CF4 pairs and a joint fit. This
roadmap delivers the velocity-centered ζ (Nusser's statistic) and runs ξ_Tu only as a cross-check
(Stage 5's bridge test). Two questions:

1. **Which statistic is the thesis result?** Recommendation: ζ as primary, with ξ_Tu,1 as the
   sign-gated cross-check. Reason: Nusser's numbers, his mock procedure and his fσ8 fit all exist
   for ζ, and ζ's window correction needs only the density randoms of Stage 4. If that is agreed,
   the README's "primary target" line is to be changed (not done here).
2. **Is Ψ∥/Ψ⊥ in scope?** If yes, it needs a stage; none of the stages below plans it. If not, the
   README should drop it. Recommendation: out of scope unless Adi wants it, since CF4
   velocity–velocity statistics already exist (Courtois et al. 2023; Wang et al. 2026, see the prior
   work section below).

What ξ_Tu needs on the sky that ζ does not: it is normalized by the *realized* pair count, so it
needs no density randoms for its normalization. But its window dipole now comes from how the
*velocity* tracers are distributed around each group, so it needs velocity-tracer randoms (built
from the S_k of Stage 4B) or an equivalent subtraction. If ξ_Tu,1 becomes primary, Stage 4B gates
Stage 6 as well.

---

## What changes when you leave the box

| | MDPL2 box | Real sky |
| --- | --- | --- |
| Geometry | periodic, full volume | **not periodic** (rule 3 no longer applies), observer at origin, SDSS footprint only |
| Density tracer | every halo, n̄ known exactly | flux-limited groups: n̄_T falls with distance, so it must be modelled with randoms |
| Velocities | exact | σ_u grows roughly in proportion to cz (hundreds to thousands of km/s); non-Gaussian |
| Truth | known | unknown. Every check is internal consistency or a comparison with mocks |
| n̄ V_b normalization | `box_number_density` | **expected count from randoms in the masked shell** |

Nusser's setup, for reference (Nusser 2017, §4–6): CF3 with cz < 10,000 km/s (~4,600 objects),
weight w = 1, objects placed at **redshift** positions in the **LG frame**, 2MRS weighted by 1/φ(r),
bins 7 h⁻¹ Mpc wide (9 points to 63), 100 bootstrap draws of u for error bars, 30 mocks for cosmic
variance, fσ8 fitted only on the 7 points at r > 15.

**Same-size sample:** at cz < 10,000 there are **4,481 CF4 groups inside the Tempel footprint**
*(measured)*. That is almost exactly Nusser's ~4,600, so his error budget is a fair first guess
for yours. **[2026-10-18]** The primary sample no longer uses this cut (Stage 2): with no cz cut there
are 26,302 CF4 groups in the footprint, and the same-size comparison holds only for the cz < 10,000
variant.

### [2026-11-10] What the no-cz-cut decision changes downstream

The 2026-10-18 decision (Stage 2: no cz cut, 26,302 T velocity centers) was not carried into the
later stages, which still assumed Nusser's shallow sample. It changes three things. Stages 5, 8, 9
and 10 point back here.

- **Weights.** The primary T velocity sample runs to cz ≈ 31,000 with median σ_u 4,430 km/s.
  Nusser's w = 1 was chosen for cz < 10,000.
  - *Rough estimate* (it uses the median σ_u as an rms and ignores the density shot noise): with
    w = 1 the velocity-noise part of the error goes as sqrt(Σσ_u²)/N. Take σ_u ≈ 1,466 km/s for the
    4,480 centers at cz < 10,000 and 4,430 km/s for the other ~21,800. Adding the deep centers
    changes the error from ≈ 22 to ≈ 25 in the same units: 6× more centers and slightly worse
    noise. Inverse-variance weights give ≈ 18, about 20% better than the shallow sample alone.
  - The real gain of depth is volume, about 27× more, which is what reduces cosmic variance.
  - **Decision for you and Adi: the weighting scheme.** Recommendation:
    w_α = 1/(σ_u,α² + σ*²), with σ* the small-scale dispersion (`ShellConfig.sigma_star` ≈ 250 km/s).
    σ* also defuses the 228 `eDM = 0` groups (Stage 1, item 5), which would otherwise get infinite
    weight. Possibly add a factor for the density shot noise where n̄_T(s) is low. Keep w = 1 only
    for the cz < 10,000 Nusser-like variant. Choose on mocks before looking at data. Reason: under
    w = 1 the noisiest 80% of the centers set the error.
  - So Stage 5's estimator must take weights, and its agreed normalization must say whether it is
    per center (the expected count around each center, which gives very large weights where n̄ is
    small) or a ratio of sums. That choice is tied to the weights.
  - **[2026-12-14] Decided, superseding the recommendation above:** **w = 1** for every center, and
    a **single ratio-of-sums normalization** for every estimator normalized by randoms. Depth: no cut
    plus the cz 0–10,000 / 10,000–20,000 / 20,000–30,000 shells, with the options kept open. On
    notebook 18's mocks, w = 1 at no cut has σ(A) 0.173 against 0.753 for inverse variance. The
    numbers and the known cost of the ratio of sums are in
    [advisor_notes.md](advisor_notes.md), 2026-12-14.
- **Mocks (Stage 9).** "R ≈ 165 h⁻¹ Mpc → 27 spheres" holds only for the cz < 10,000 variant. At
  full depth the reach is about 305 + 64 ≈ 370 h⁻¹ Mpc, so only a handful of independent
  SDSS-shaped cones fit in the 1000 h⁻¹ Mpc box. Stage 9 sets out the options. **[2026-12-14]**
  With w = 1 and no cut, the full-depth strategy is required, not optional.
- **Bootstrap expectation (Stage 8).** Nusser's "bootstrap bars smaller than cosmic variance" is a
  statement about a shallow sample. At full depth measurement noise may dominate, and that is not
  by itself a bug.

---

## Prior work on the same data, and what is new here

**[2026-11-10]** Gathered on 2026-11-10 from abstracts and citing papers only. **Every number
below must be checked against the paper's PDF before it is quoted.** Apart from Nusser (2017), the
PDFs are not in `literature/` yet; adding them (with `.txt` twins) is a to-do.

| Paper | Data | Method | Result | What it means for us |
| --- | --- | --- | --- | --- |
| Nusser 2017, MNRAS 470, 445 (`literature/1703.05324v2`) | CF3 at cz < 10,000 × 2MRS | Velocity-centered shell dipole | fσ8 = 0.40 ± 0.08 (ζ^V) | The method parent |
| Howlett et al. 2022, MNRAS 515, 953 (arXiv 2201.03112) | SDSS PV catalogue: 34,059 early-type galaxies, FP distances, 7,016 deg², z < 0.1, mean distance error 23% | Catalogue; zero point tied to CF3 (0.004 dex, excluding cosmic variance and CF3's own error), cross-checked against the 2M++ reconstruction; 2,048 mocks reproducing the selection | Preliminary bulk flow only; no growth rate | CF4's SDSS FP source (Stage 4), so most of the T velocity sample by number |
| Lai, Howlett & Davis 2023 (arXiv 2209.04166) | SDSS PV density and velocity fields | Maximum-likelihood fields method | fσ8 = 0.405 +0.076/−0.071 (stat) ± 0.009 (sys), z_eff = 0.073; their Planck 2018 expectation there is 0.448 | A growth rate from the same velocities |
| Qin, Howlett & Parkinson 2025 (arXiv 2411.09571) | Same sample | Auto and cross power spectra of the density and momentum fields | fσ8 = 0.413 +0.050/−0.058, z_eff = 0.073 | The same velocities in Fourier space |
| Lyall, Blake & Turner 2024 (arXiv 2407.18684) | 6dFGS and SDSS PV | Two-point correlation functions of galaxies and velocities ("the first cosmological analysis of the SDSS galaxy and velocity correlation functions") | SDSS: fσ8 = 0.329 +0.081/−0.083, z_eff = 0.073 (as quoted in a DESI comparison table; secondary source, to confirm) | **The closest prior work in kind:** a configuration-space density–velocity correlation on the same velocities |
| Turner, Blake & Ruggeri 2023 (arXiv 2207.03707) | 6dFGS | The same correlation-function framework, separations 27–123 h⁻¹ Mpc | fσ8 = 0.358 ± 0.075 | The framework; the README cites Turner+ 2021 for it |
| Adams & Blake 2020 | 6dFGS | Density–velocity | fσ8 = 0.384 ± 0.052 | A southern, shallower comparison |
| Said et al. 2020 (arXiv 2007.04993) | 6dFGS + SDSS FP (15,894 galaxies) | Velocities against 2M++-predicted velocities | fσ8 = 0.338 ± 0.027, z_eff = 0.035 | Reconstruction-based, smaller error, different method |
| Boubel et al. 2024 (arXiv 2301.12648) | CF4 Tully–Fisher | Velocities against 2M++ predictions | fσ8 = 0.35 ± 0.02, z = 0.017 | CF4 TF alone, nearby |
| Courtois et al. 2023 (arXiv 2211.16390) | CF4 | ψ1 velocity statistic | fσ8 = 0.32 ± 0.07 (groups), 0.36 ± 0.06 (individuals) | CF4 velocity–velocity; groups against individuals |
| Wang, Feldman, Watkins & Yang 2026 (arXiv 2604.08314) | CF4 groups | Velocity correlation function | fσ8 = 0.384 +0.116/−0.194 | They note that CF4's north/south anisotropy inflates the errors |
| arXiv 2605.00450 (2026, "CosmicFlows-4++") | 65,331 distances to z = 0.1 | — | fσ8 = 0.344 ± 0.105 | An extended CF4 |
| DESI DR1 Peculiar Velocity Survey (arXiv 2512.03229–03231) | Independent data at z ≈ 0.07 | Correlation functions (Turner et al.); three-method consensus | fσ8 = 0.391 +0.080/−0.081 (correlation functions); consensus fσ8(z = 0.07) = 0.450 ± 0.055 | An independent check at the same depth |

**What this means.** The SDSS FP velocities have already given fσ8 three times, at ±0.05–0.08,
all consistent with ΛCDM and with each other. Those analyses use near-optimal weighting and scales
down to the limits of their models. A unit-weight shell dipole fitted only at r > 15 h⁻¹ Mpc will
not beat them. So the honest framing of this project's result is a **consistency measurement with
a different estimator and a different density tracer**, not a tighter constraint. These values
(0.33–0.41 on the same velocities, 0.45 from DESI) are the comparison targets for Stage 11, in
addition to Nusser's.

**What is new here** (claims to confirm with Adi). *To check:* which galaxy sample each prior paper
used as its density field; this could not be verified from the abstracts.

1. Nusser's shell-dipole estimator has not been applied to these velocities. It is first order in
   u, lives in configuration space, and its dipole is protected by symmetry from any systematic
   that is isotropic around the velocity object (for example, FP residuals that depend on
   environment land in the monopole).
2. The density field is the Tempel friends-of-friends groups, one count per group with the fingers
   of god collapsed, rather than galaxies.
3. CF4's recalibrated zero point and its mix of methods inside groups, with the per-source split
   (Stage 8B) as a check.
4. The same estimator on 2MRS × CF4 groups, a direct CF3 → CF4 update of Nusser.

---

## Stage 1: Read and audit the catalogs  → `notebooks/11_real_catalog_audit.ipynb`

<!-- roadmap
missions: |
  [x] EDD loader for the three files, with the column dictionary and tests
  [x] The four traps reproduced and explained in notebook 11
  [x] Sky maps, n(cz) histograms and `Vpec` against cz
  [x] The $\sigma_u$ puzzle answered: `Vpwf` uses log₁₀ where ln is meant
plots:
  - file: stage01_ncz_histograms.png
    caption: "n(cz) of Tempel, 2MRS and CF4 as published"
    notes: >
      Each catalog has the depth it should. Tempel's 305,952 galaxies rise to a peak at 20,000–25,000 km/s
      and stop at z = 0.1 (cz = 29,979). 2MRS (43,526) is shallow and peaks at 5,000–10,000. The 38,057
      CF4 groups show a nearby Tully–Fisher bump plus the SDSS FP population, which ends at about 30,000.
  - file: stage01_vpwf_log_base.png
    caption: "Published `Vpwf` against `Vpds`, the ln rebuild and the log₁₀ rebuild"
    notes: >
      This figure settles the $\sigma_u$ puzzle. The published `Vpwf` matches Watkins & Feldman's
      estimator rebuilt with log₁₀ exactly (median ratio 1.0000). Against the ln rebuild it is a
      constant 0.4343 = 1/ln 10, and against `Vpds`, which contains no log, the cloud follows slope
      1/ln 10 near the origin. So EDD's `Vpwf`, and `Vpec` beyond Vls = 3,000 km/s, are 2.3× too small
      (notebook 13).
  - file: stage01_velocity_vs_cz.png
    caption: "Peculiar velocity against cz, with the eDM-predicted $\\sigma_u$ band"
    notes: >
      For `Vpds` and the ln rebuild, the observed scatter (dashed) lies on the scatter eDM predicts
      (dotted) at every depth: std/$\sigma_u$ = 0.99 at 5,000 km/s and 0.88 near 29,000, so eDM is a
      correct, slightly conservative error. The two published log₁₀ columns stay at about 0.41 of it.
      All four medians are flat at zero (each bin within 2σ from 3,000 to 28,000 km/s), so there is no
      H0 mismatch.
-->

**What this stage is for.** Get to know the raw data before trusting any of it. Load the three
EDD files exactly as they are and read what every column means. Confirm that the units, ranges and
counts are what you think they are. Find the traps (shared IDs, mislabeled units, columns that
mean something other than their name). Nothing physical is computed yet. The output is a loader
you trust and a notebook of sanity plots.

**Do.** Write a loader in `src/dvcorr/pipeline/real_catalogs.py`. EDD CSVs have **5 header lines**
(title, names, formats, units, descriptions): `header=1, skiprows=[2,3,4]`. Port it from
`Imports from old repo/data_loader.py::read_cf4_csv`, which already does this. Turn the
descriptions row into a column dictionary and read it. It is the documentation.

**Expect (measured):**

- CF4 velocities: 38,057 groups, no NaNs, `Vcmb` from −617 to 32,575 km/s. `CF4_Groups.csv` lists
  the same `pgc` values in the same row order, so the two files join row by row.
- Tempel is a **galaxy table with group membership**, in the words of the EDD description. It has
  305,952 rows, one per galaxy: `ID` and `pgc` are unique, and `zobs`, `zcmb`, `pE`… are
  per-galaxy values. Each row carries its group's `IDg`, `Ng`, `Rg` and `dc`. The group catalog is
  *derived* from it by collapsing rows (Stage 2). The footprint is ≈ 7,600 deg², which matches
  SDSS Legacy.
- **Trap 1: `IDg = 0` covers all 130,010 isolated galaxies.** If you collapse by `IDg` naively,
  they merge into one fake group of 130k members. A singleton's identity is its galaxy `ID`.
- **Trap 2:** 375 groups have no `Rg = 1` row, because the clipped table dropped the brightest
  member. 1.5% of groups have fewer rows than `Ng`. `Ng`'s description says "Tempel+14 group"
  while `IDg` says "Tempel+17", so `Ng` is a parent-catalog richness, not the number of rows here.
- **Trap 3, units lie:** the units row says RA is in `hour`, but values reach 359.998, so it is
  degrees. Always check the ranges, not the labels.
- **Trap 4: `gVcmb` is not a clean group velocity.** "Group velocity in CMB frame" differs between
  members of the same group in 19% of groups. `IDg = 1558` has 6,503, 7,578 and 6,441 km/s among
  its six brightest members. `dc` ("co-moving distance to group", H0 = 67.8) is constant within
  **every** group.
- CF4 is on its own H0 scale. `Vpds = fV − 74.6·D` holds exactly, and `Vcmb/D` ≈ 71.5. Distances
  `D` are in Mpc on H0 ≈ 74.6, so they are **never** used as positions.
  *Stage 1 correction:* the exact relation is `Vpds = (fV − 74.6·D)/(1 + 74.6·D/c)`; see notebook 11.

**Plots and the intuition to check them against:**

1. Mollweide sky maps of both catalogs. CF4 is all-sky with a Zone-of-Avoidance gap. Tempel
   should be essentially the contiguous northern SDSS Legacy area. If extra patches appear, find
   out why before going on.
2. n(cz) histograms. Tempel peaks around 15,000–25,000 and is cut at z = 0.1. CF4 has a nearby
   bump plus the SDSS FP population out to about 30,000.
3. `Vpec` against cz. The median should stay ≈ 0 at every depth *(measured: −13, −2, +16, +27,
   −64 km/s)*. A median that drifts linearly with cz means an H0 mismatch, since δv ≈ (δH0/H0)·cz.
4. **Open puzzle to settle here:** the naive noise σ_u = (ln10/5)·eDM·cz *exceeds* the total
   measured `Vpec` scatter by 2–2.5× at every depth *(measured: 1,466 predicted vs 670 observed at
   5–10k km/s)*. Noise cannot be larger than signal plus noise, so `eDM` is not the error on `Vpec`
   in the way the formula assumes. Possible causes: the group √N reduction, or how `Vpec` is
   defined (it equals `Vpwf` for 94% of rows and differs for 2,125 nearby ones). This must be
   resolved before Stage 8.
   *Stage 1 answer:* the published `Vpwf = fV/(1+fV/c)·log10(fV/(74.6 D))` uses log₁₀ where
   Watkins & Feldman use ln, so it (and `Vpec` beyond Vls = 3,000) is ln 10 = 2.3× smaller than v.
   With ln restored, std(v/σ_u) ≈ 0.91–0.98 beyond 5,000 km/s: eDM is a correct, slightly
   conservative error. Which velocity to correlate is a Stage 2 decision (notebook 11, §7).
   **[2026-11-10]** Confirm the log₁₀ finding with the CF4/EDD maintainers before it is quoted in a
   thesis. The analysis does not depend on it, because u is rebuilt with ln (Stage 2).
5. 228 groups have `eDM = 0`, all within D < 110 Mpc. Under inverse-variance weights they would
   get infinite weight. It is harmless under Nusser's w = 1, but note it.

**Naming (rule 9):** done — the file was `SDSS_Temple.csv` and has been renamed, with the
`config/paths.py` default, to `SDSS_Tempel.csv`.

**Done when:** the loader returns the three tables with the counts above; every trap is reproduced
and explained in the notebook; and the σ_u puzzle has a written answer, or is explicitly parked
with a plan.

**Lessons:**

1. **Read the ranges, not the labels.** The units row says RA is in hours, but the values are
   degrees. `gVcmb` is not one group velocity: it differs between members of one group in 19% of
   groups. `Ng` is a richness from the parent Tempel+14 catalog, not the number of rows present.
2. **Tempel is a galaxy table, not a group table.** `IDg = 0` labels 130,010 unrelated isolated
   galaxies, so a naive group-by fabricates one 130,000-member "group". A tracer's identity has to be
   built (Stage 2), not read off a column.
3. **A noise larger than the signal is a definition bug, not physics.** The σ_u puzzle came from
   EDD's `Vpwf` using log₁₀ where Watkins & Feldman use ln, so `Vpwf` and `Vpec` beyond
   Vls = 3,000 are 2.3× too small. With ln restored, eDM is a correct, slightly conservative error.
   Rebuilding a published column from its own inputs is what found it.
4. **CF4 sits on its own H0 ≈ 74.6, so `D` is never a position.** Positions come from the
   redshift. The `Vpec` medians are flat at zero at every depth, so there is no H0 mismatch in the
   velocities.
5. **Every special value needs a note before it can bite.** 228 groups have `eDM = 0`, which is
   harmless under Nusser's w = 1 but means infinite weight under inverse-variance weighting.

**Prompt to start it:**

```text
Start Stage 1 of docs/real_data_roadmap.md (read and audit the real catalogs).
Read CLAUDE.md and that stage first. Before writing code: confirm with me the rename
SDSS_Temple.csv -> SDSS_Tempel.csv (rule 9) and the module name for the loader.
Then: write the EDD loader in src/dvcorr/pipeline/real_catalogs.py (port read_cf4_csv
from "Imports from old repo/data_loader.py"), expose the column-description dictionary,
add tests on a tiny synthetic EDD-format CSV, and build notebooks/11_real_catalog_audit.ipynb
as a thin consumer: column dictionary, the four traps, the sky maps, the n(cz) histograms, Vpec vs cz,
and the eDM -> sigma_u vs observed-scatter comparison. Compare every number against the
roadmap's "Expect (measured)" list and tell me where they disagree. Investigate the sigma_u
puzzle (read the EDD column descriptions; reproduce Vpds and, if possible, Vpwf from DMzp, fV, D)
and report what you find. Explain each check so I can verify it myself.
```

### Stage 1 addendum [2026-10-14]: audit 2MASS and the CF4 sources → extends notebook 11

<!-- roadmap
missions: |
  [x] 2MRS ($K \le 11.75$) loaded and audited (notebook 11 §9–10)
  [x] CF4 method breakdown tabulated from `CF4_Groups.csv` (§11)
  [x] Per-method sky maps, n(cz) and median-`Vpec` drift; no source drifts (§11)
  [ ] CF4 individual-galaxy table downloaded from EDD, loaded and counted per source
plots:
  - file: stage01_addendum_three_catalogs_sky.png
    caption: "Tempel, 2MRS and CF4 on one sky (equatorial Mollweide)"
    notes: >
      Tempel is the one contiguous northern SDSS cap (about 7,400–7,600 deg²). 2MRS and CF4 cover the
      sky outside the Zone of Avoidance, and 2MRS's edge at |b| = 5° is sharp, with zero galaxies inside
      it. At cz < 10,000 km/s the SDSS footprint holds 4,481 CF4 groups and the 2MRS mask 12,077, so M
      gives 2.7× more velocity centers.
  - file: stage01_addendum_source_drift.png
    caption: "Median ln-scale velocity against cz, per CF4 distance method"
    notes: >
      A zero-point error would make one source's median drift linearly with cz. None does: every
      implied modulus offset is within about 1.7σ of zero (TF −0.020 ± 0.012, SNIa −0.034 ± 0.020,
      6dF-like FP −0.034 ± 0.027, SDSS-like FP −0.003 ± 0.010 mag). The 6dF-like FP sits a constant
      ~400 km/s above the SDSS-like FP. That is either a bulk flow or a calibration offset, and Stage 8B
      decides which.
-->

**What this adds.** The two new inputs get the same scrutiny as the first three files: the 2MASS
catalog and the CF4 individual-galaxy table. CF4 also gets broken down by distance source, so the
source split in Stage 8B starts from known counts and known quirks.

**Do.**

- **Get the data.** *Done for 2MRS (2026-10-14):* `data/2MRS_K<11.75.txt`, Nusser's catalog,
  loaded by `load_twomrs_galaxies` and audited in notebook 11 §9–10. *Still to do:* download
  the CF4 individual-galaxy table from EDD, add its path to `config/paths.py` and give it a
  loader in `real_catalogs.py`. Check every new filename for typos (rule 9).
- **CF4 by method, from the group table already in hand.** `CF4_Groups.csv` (the file that joins
  row by row with the velocities) has `Nc, Nsn, Nfp, Ntf, Nsbfo, Nsbfi` and per-method
  `DM_*`/`eDM_*`. Tabulate how many groups each method has and how many methods each group mixes.
- **CF4 individuals.** Read the column dictionary, find the source label (or per-source DM
  columns), and count galaxies per source. Work out how individuals map to groups (the group `pgc`
  is presumably the principal galaxy; check it). Then check that the group DM is the
  1/σ²-weighted mean of its members, as the group table's description says.

**Expect.**

- The group method counts measured 10-14 (see "The advisor's plan").
- 2MRS *(measured 10-14, notebook 11 §9)*: 43,526 galaxies (Huchra: 43,533), `K_tc` ≤ 11.75
  in every row, zero galaxies outside the |b| ≥ 5° (8° toward the bulge) mask, median
  heliocentric cz 8,401 km/s. Velocities are **heliocentric only**: Stage 3 converts them. At
  cz < 10,000 the SDSS cap holds 6,303 2MRS galaxies against 40,839 Tempel galaxies, and
  12,077 CF4 groups lie in the 2MRS mask against 4,481 in the SDSS footprint.
- 6dFGS FP: southern sky only (δ < 0). SDSS FP: inside the SDSS footprint.

**Plots and the intuition to check them against:**

1. A sky map of each CF4 source. SDSS FP should sit inside the Tempel footprint and 6dF FP in the
   south. TF and SNIa cover the whole sky.
2. n(cz) per source. FP reaches about 30,000. TF and SNIa should be concentrated at lower cz.
3. **Median `Vpec` against cz, per source.** This is the cheapest 6dF test there is. A zero-point
   offset δm in a source's distance moduli gives δv ≈ (ln10/5)·δm·cz, a median that drifts
   linearly with cz *for that source only*. (Use the ln-restored velocity from §7 of notebook 11.)
4. 2MASS sky map, n(cz), and its overlap with Tempel inside the SDSS footprint.

**Done when:** both new files load with their counts, every source has a sky map, an n(cz) and a
median-Vpec(cz) curve, and any source whose median drifts has been flagged.

**Lessons:**

1. **2MRS needs converting before it can share a coordinate system.** Its velocities are
   heliocentric only, unlike Tempel and CF4. Stage 3 converts them with Tempel's formula and apex.
2. **No CF4 source shows a zero-point drift.** Every implied modulus offset is within about 1.7σ
   of zero. But the 6dF-like FP sits a constant ~400 km/s above the SDSS-like FP. A constant offset
   is not a drift: it is either a bulk flow or a calibration offset, and only Stage 8B can tell which.
3. **The CF4 groups already split almost cleanly by method** (96% use one method), **but not by
   source.** `Nfp` merges SDSS FP and 6dFGS FP, so separating the advisor's prime suspect needs the
   individual-galaxy table.
4. **M has far more velocity centers than T.** At cz < 10,000 the 2MRS mask holds 12,077 CF4 groups
   against 4,481 in the SDSS footprint, 2.7× more, because 2MRS covers the whole sky outside the
   Galactic plane.

**Prompt to start it:**

```text
Do the Stage 1 addendum of docs/real_data_roadmap.md (2MASS + CF4 sources audit), extending
notebooks/11_real_catalog_audit.ipynb. Read CLAUDE.md, docs/advisor_notes.md and that section first.
Before writing code: tell me which 2MASS and CF4-individual files you need, and confirm the
filenames and the 2MASS product with me. Then add loaders to src/dvcorr/pipeline/real_catalogs.py
(with tests on tiny synthetic files), tabulate the CF4 method breakdown from CF4_Groups.csv,
and add the per-source sky maps, n(cz), and median Vpec vs cz (ln-restored velocity) to notebook 11.
Re-execute the notebook (rule 11). Tell me which sources, if any, show a zero-point drift.
```

---

## Stage 2: Build the two analysis samples  → `notebooks/12_analysis_samples.ipynb`

<!-- roadmap
missions: |
  [x] Tempel collapsed to one row per group, singletons kept; the duplicate test passes
  [x] CF4 velocity sample inside the footprint at all depths (26,302 objects)
  [x] Counts match the roadmap, with the cz < 10,000 differences explained
  [x] 2MRS (M) pair built, counts matrix filled, sky plots of both pairs
  [ ] Phase B per-source velocity samples (waits for the CF4 individual table)
plots:
  - file: stage02_tempel_pair_sky.png
    caption: "The T pair: Tempel tracers and the CF4 velocity sample, all depths"
    notes: >
      The 179,681 Tempel tracers (49,671 groups plus 130,010 singletons, one row each) and the 26,302
      CF4 velocity centers fill the same cap, and no CF4 center falls outside it. pgc 39346 is the only
      group in the footprint that is dropped: it has fV = 0, so its u is undefined (rule 5).
  - file: stage02_twomrs_pair_sky.png
    caption: "The M pair: 2MRS tracers and the CF4 velocity sample, all depths"
    notes: >
      The 43,526 2MRS galaxies and the 38,003 CF4 centers inside the 2MRS mask, which leaves only the
      plane strip empty. Every T velocity center is also an M center. Without a cz cut, 38% of M's
      centers lie beyond 20,000 km/s, where 2MRS has about 1,100 galaxies, so a depth cut for M is worth
      revisiting.
-->

**What this stage is for.** Turn the raw tables into the two lists the estimator actually uses.
The first is **one row per Tempel group**, with a single center: the density tracer. The second is
**one row per CF4 object** that passes the cuts: the velocity tracer. Every later stage reads only
these two samples, so a mistake here, such as counting a group several times or merging the
singletons, would silently corrupt everything downstream.

**Tempel groups:**

- Keep one row per group: real groups by `IDg > 0`, and singletons by `ID`. The angular center is
  the `Rg = 1` member, or the lowest `Rg` present (Trap 2). The radial position comes from `dc`,
  which is constant within each group (Trap 4), not from `gVcmb` or the member's `zcmb`.
- **Recommended primary sample:** all unique groups, singletons included. This is the closest
  analogue of Nusser's all-galaxy 2MRS field. Richness cuts (`Ng ≥ 2`, `Ng ≥ 6`) come later as
  splits.

**CF4 velocities:** keep objects inside the Tempel footprint, **at every depth: no cz cut for now**
(decided 2026-10-18; `SampleConfig.velocity_cz_max = None`). Nusser's cz < 10,000 km/s stays available
as a variant (`velocity_cz_max=10_000.0`). Drop missing values; never fill them (rule 5).

**Expect (measured):** 49,671 real groups + 130,010 singletons in total. At cz < 10,000 there are
6,367 groups with Ng ≥ 2, 15,278 singletons, and 4,481 CF4 objects inside the footprint.
*Stage 2 result (notebook 12):* 49,671 + 130,010 = 179,681 tracers reproduce. **With no cz cut**
(2026-10-18), 26,303 CF4 groups lie inside the footprint and the velocity sample is **26,302**: pgc 39346
(fV = 0, `Vpwf` a filler 0) has no defined u and is dropped (rule 5). The sample reaches `Vcmb` =
31,105 km/s (median 21,120; median σ_u 4,430 km/s), and 9,473 centers lie within 64 h⁻¹ Mpc of the
end of the Tempel field (cz 29,979), so their outer shells are incomplete; Stage 4's randoms must carry
that. *cz < 10,000 variant (checked in the tests):* 4,481 CF4 groups in the footprint, 4,480 in the
sample, and **6,360 Tempel groups / 15,272 singletons**: the 6,367 / 15,278 above were cut on `gVcmb`,
which is not the Tempel group velocity (243 singletons differ from their own c·zcmb by > 500 km/s). The
group redshift is the mean member `zcmb`, which `dc` encodes. *M pair (notebook 12 §6):* 43,526 2MRS
galaxies, one row each; 38,007 of the 38,057 CF4 groups lie inside the 2MRS mask, and the velocity
sample is **38,003** (4 calibrators at `Vcmb` = 0 with undefined u dropped, pgc 39346 among them).
Every T velocity center is also an M center. At cz < 10,000 the mask holds 12,077, as notebook 11 §10
found. Without a cz cut, 38% of the M velocity centers lie beyond 20,000 km/s, where 2MRS has only
~1,100 galaxies: a depth cut for M is worth revisiting once the estimator runs.
u = EDD's `Vpec` ramp with the natural log restored (decided 2026-10-18); primary richness = all
groups and singletons (decided 2026-10-15).

**[2026-10-14] 2MASS and the per-source samples.**

- **2MASS density sample (M):** one row per tracer. If the product is a group catalog, collapse it
  the same way as Tempel (watch for the same singleton trap). CF4 objects are then selected inside
  the **2MASS** mask, which is nearly all-sky, so far more CF4 centers survive than the 4,481 inside
  SDSS.
- **Velocity samples:** Phase A is the CF4 groups, as above. Phase B is the CF4 individuals, one
  sample per source, each tagged by its source and cut the same way (cz, mask). A galaxy measured
  by two sources appears in *each* source's sample, never twice in one sample. The duplicate test
  runs per sample.
- Every sample is a pair (density field, velocity sample), so the counts table becomes a matrix:
  {T, M} × {groups, each source}.

**Done when:** the note's duplicate test passes (one row per group and per CF4 object), the counts
match, and a sky plot of the two samples (all depths since 2026-10-18; cz < 10,000 before) shows
CF4 centers sitting inside the Tempel footprint. **[2026-10-14]** The same holds for M, and the counts matrix is filled in.

**Lessons:**

1. **The group redshift is the mean member `zcmb`, which `dc` encodes, never `gVcmb`.** Cutting on
   `gVcmb` gave the roadmap's 6,367 / 15,278, and the right column gives 6,360 / 15,272. 243
   singletons differ from their own c·zcmb by more than 500 km/s in `gVcmb`.
2. **A published zero can be a filler, not a measurement.** pgc 39346 has fV = 0 and a filler
   `Vpwf` = 0. Four calibrators sit at `Vcmb` = 0 with undefined u. Each is dropped and counted,
   never kept as a zero velocity (rule 5).
3. **Without a cz cut the velocity sample runs to the end of the density field.** The sample grows
   from 4,480 to 26,302, but the added centers are deep (median `Vcmb` 21,120 km/s, median σ_u
   4,430 km/s), and 9,473 of them lie within 64 h⁻¹ Mpc of the z = 0.1 edge. The randoms have to
   carry that edge.
4. **The two density fields cover different volumes.** Every T velocity center is also an M center,
   but 38% of the M centers lie beyond cz 20,000, where 2MRS has about 1,100 galaxies. Whether M
   needs its own depth cut is a question this stage raised.

**Prompt to start it:**

```text
Start Stage 2 of docs/real_data_roadmap.md (build the two analysis samples).
Read CLAUDE.md and that stage first; Stage 1's loader is in
src/dvcorr/pipeline/real_catalogs.py. Add library functions that (a) collapse the Tempel
galaxy table to one row per group, keeping singletons (IDg == 0) as their own groups keyed by ID,
centering on Rg == 1 or the lowest Rg present, taking the radius from dc; and (b) select CF4
objects by a cz cut and a footprint membership test. Put the cut values in a config dataclass
(rule 4), not inline. Add tests: duplicate test, singletons kept separate, missing-Rg=1 fallback,
no velocity ever filled (rule 5). Extend notebook 11 (or start 12) with the counts table and a
sky plot of both samples. Check every count against the roadmap's "Expect (measured)" line and
explain any difference. Ask me before choosing the primary richness cut.
```

---

## Stage 3: Put both catalogs in the same redshift-space coordinate system  → `notebooks/14_redshift_space_positions.ipynb`

<!-- roadmap
missions: |
  [x] Tempel's cosmology (`H0_TEMPEL`, `Om0_TEMPEL`) in `config/cosmology.py`; `H0_CF4` is already there
  [x] $s_T$, $s_V$ and $s_M$ in h⁻¹ Mpc from one χ(z) in Tempel's Ωm; `dc` converted with Tempel's h = 0.678
  [x] Check 0: Tempel and CF4 use the same CMB apex (dipole fits to `zcmb − zobs` and `Vcmb − Vhel`)
  [x] Check 1: `dc` rebuilt as the mean member χ(`zcmb`), agreeing to rounding except for the 752 incomplete groups
  [x] Check 2: pgc matches show no trend with cz or with the cosine to the CMB apex, at group and galaxy level
      (frame passes, its apex structure fully explained; CF4's `Vhel` offset from Tempel grows with cz
      and depends on the sample, cause not identified; closed 2026-12-01 as known and small against
      the error, the Stage 12 injection confirms)
  [x] Check 3: 2MRS converted to the CMB frame with Tempel's additive formula and checked against Tempel and CF4
  [x] Frame decision written down (CMB primary, LG as a Stage 12 run)
plots:
  - file: stage03_cmb_apex_by_cz.png
    caption: "Check 0: the CMB-correction dipole refitted per cz bin"
    notes: >
      Tempel's additive dipole is flat at 368.9 km/s in every bin, toward (263.3°, 47.9°) with rms
      1.2 km/s, which is the rounding of `zcmb`. The exact form drifts down by z·V, from 367 to 337 km/s,
      so Tempel used the additive form. Beyond 5,000 km/s CF4 is an exact additive dipole too: 371.0 km/s
      toward (264.15°, 48.26°), rms 0.29 km/s. The two apexes are 0.64° and 2.1 km/s apart, which passes.
  - file: stage03_dc_rebuild.png
    caption: "Check 1: `dc` rebuilt as the mean member χ(`zcmb`)"
    notes: >
      With Tempel's h = 0.678 and Ωm = 0.308 (blue), all 178,929 tracers whose member rows are all
      present lie inside the rounding allowance. The median fractional offset is −8×10⁻⁷. MDPL2's
      h = 0.6777 (orange) would show as a +4.4×10⁻⁴ ramp. The 752 incomplete groups (right, orange)
      are off by up to 24 Mpc, because members beyond the EDD clip still count in `dc`.
  - file: stage03_radius_histograms.png
    caption: "All four samples on one h⁻¹ Mpc axis (CMB frame, one χ(z))"
    notes: >
      Tempel tracers reach $s_T$ = 305 h⁻¹ Mpc (median 203), and the CF4 centers in SDSS reach 303
      (median 208), so the velocity centers run to the end of the density field and their outer shells
      are incomplete. 2MRS peaks at 40–100 h⁻¹ Mpc (median 84). One CF4 center in SDSS, 43 in the 2MRS
      mask and 22 2MRS galaxies have cz ≤ 0 and no position. They are to be dropped in Stage 5.
  - file: stage03_check2_group_residual.png
    caption: "Check 2, group level: $s_V - s_T$ for 25,439 pgc matches"
    notes: >
      The scatter is legitimate: 0.05 h⁻¹ Mpc for singletons and pairs, 1–1.5 h⁻¹ Mpc for Ng ≥ 6, where
      the Tully and Tempel group definitions differ. There is no apex trend. The median is flat to
      cz ≈ 10,000 and then curves down to −0.11 h⁻¹ Mpc at cz ≈ 28,700, while the frame residual stays
      flat. It comes from CF4's heliocentric velocities, which sit below Tempel's for the faint objects
      that dominate this sample (−14 km/s for singletons at 28,500) but above them for 2MRS-bright
      galaxies at the same depth. It is real but 4–5× below the 0.5 h⁻¹ Mpc inner bin.
  - file: stage03_check3_twomrs_tempel.png
    caption: "Check 3: $s_M - s_T$ for 8,848 2MRS × Tempel matches"
    notes: >
      2MRS, converted with Tempel's additive formula and the Check 0 apex, lands in Tempel's system to
      rounding. The frame residual has median −0.005 km/s and σ 1.27 km/s, and galaxy-level $s_M$ − χ(`zcmb`)
      is −0.004 ± 0.014 h⁻¹ Mpc. There is no trend with cz or with cos θ_apex.
-->

**What this stage is for.** Check, and make sure, that Tempel positions and CF4 positions are
**the same kind of coordinate**. That means the same frame (CMB), the same redshift-to-distance
formula, the same units (h⁻¹ Mpc), and the same observer at the origin. The pair separation
r = s_V − s_T only means something if both ends of it live in one coordinate system. A mismatch
here (Mpc against h⁻¹ Mpc, or χ(z) against cz/100) shifts every separation and produces a fake
dipole. At z = 0.1, cz/100 and χ differ by 7 h⁻¹ Mpc (2.4%).

**[2026-10-20] What Tempel did (Tempel et al. 2017, `literature/1704.04477v1`).** These are all
checked against `SDSS_Tempel.csv`.

- **Cosmology (§1):** flat Planck 2015, **H0 = 67.8, Ωm = 0.308, ΩΛ = 0.692**. Distances are in
  **Mpc**, not h⁻¹ Mpc.
- **`dc` (= `groupdist`, Appendix A) is the mean of the members' χ(z_cmb), taken over all
  members**, not χ of the mean redshift. Members missing from the clipped EDD table still count.
- **CMB correction (footnote 3) is additive:** z_cmb = z_obs − v_p/c, not the exact
  (1 + z_cmb) = (1 + z_obs)/(1 + v_p/c). The two differ by about z·v_p/c, which is at most
  0.37 h⁻¹ Mpc at z = 0.1 and varies with sky direction. That is far below redshift-space noise,
  so **use Tempel's `zcmb` as published; do not "fix" it**. The paper does not name its dipole,
  so it is fitted in Check 0.

**Do.**

- **One χ(z), in h⁻¹ Mpc.** In these units H0 cancels: χ = (c/100)∫dz/E(z) depends only on Ωm.
  H0 enters only through the factor that converts `dc` from Mpc. That factor is **Tempel's
  h = 0.678, never `conventions.HUBBLE_PARAM` = 0.6777**. Using MDPL2's h is a +4.4×10⁻⁴ fixed
  fractional offset *(measured)*, exactly what Check 1 exists to catch.
  - Compute χ in Tempel's Ωm = 0.308, so that Check 1 can pass at the rounding level. MDPL2's
    Ωm would move χ by only 0.02 h⁻¹ Mpc at z = 0.1, but there is no reason to take even that.
  - Store the values next to `H0_CF4` as `H0_TEMPEL = 67.8` and `Om0_TEMPEL = 0.308` (rule 4).
    They are catalog metadata, like `H0_CF4`, not a cosmology the project adopts.
    `CosmologyConfig.h` stays MDPL2's, because it is tied to `conventions.HUBBLE_PARAM`.
- **The three positions:**
  - Tempel: s_T = `dc` × 0.678 h⁻¹ Mpc.
  - CF4: s_V = χ(`Vcmb`/c). `Vcmb` is c·z_cmb. **Never use `fV`**, the curvature-adjusted
    velocity, which is not a redshift, even though the note's column table offers it. Never use
    `D` (Stage 1).
  - 2MRS: s_M = χ(z_cmb), with z_cmb built as described under 2MASS positions below.
  - All three get n̂ from (RA, DE), with the observer at the origin.

**Checks.**

- *Check 0 (the same CMB frame):* fit c·(`zcmb` − `zobs`) for Tempel and `Vcmb` − `Vhel` for CF4
  as a dipole v·n̂.
  - *Measured:* Tempel gives 368.9 km/s toward (l, b) = (263.3°, 47.9°) with 1.2 km/s rms, which
    is the rounding of `zcmb`. The additive form fits; the exact form leaves a trend with z.
  - CF4 gives 367.8 km/s toward (263.8°, 48.6°) with 24 km/s rms. Its `Vcmb` and `Vhel` are group
    averages, so its formula cannot be determined, and at this size it does not matter.
    *(Superseded by the Stage 3 result below: beyond cz ≈ 5,000 it can, and it is additive.)*
  - Pass: the two apexes agree within about 1° and a few km/s.
- *Check 1:* rebuild `dc` as the **mean of χ(`zcmb`) over the member rows**, in Mpc with
  H0 = 67.8 and Ωm = 0.308.
  - *Expect (measured):* agreement to the file's rounding for every group whose rows are all
    present. The median is 0.006 Mpc, 90% are within 0.014 Mpc, and `zcmb`'s half-ulp of 5×10⁻⁶
    allows about 0.02 Mpc.
  - The exceptions are exactly the **750 groups (1.5%) with fewer EDD rows than `Ng`**, off by up
    to 24 Mpc. Their members beyond the clip still count in `dc`, which is why Stage 2 takes the
    radius from `dc` and not from the rows.
  - A fixed fractional offset means the cosmology or the h used differs from Tempel's. Any
    disagreement outside the 750 is a bug.
- *Check 2:* 25,439 Tempel galaxies are also CF4 `pgc` entries *(measured)*. Run it at two
  levels.
  - **Galaxy level** (the sharp test): c·`zcmb` of the matched Tempel galaxy against CF4 `Vcmb`,
    or the χ values built from them.
  - **Group level:** s_T from `dc` against s_V. Here a scatter of a few h⁻¹ Mpc, larger in rich
    clusters, is legitimate. CF4's `Vcmb` is averaged over the Tully (2015) 2MRS group, while `dc`
    is averaged over the Tempel friends-of-friends group, so the two group definitions differ.
  - Plot the residual against cz **and against the cosine of the angle to the CMB apex**. A
    residual that grows with cz means a distance-convention mismatch. One that grows with
    cz × cos θ_apex means a CMB-formula or apex mismatch.
- **Decision for you and Adi (rule 1):** `conventions.REFERENCE_FRAME = "cmb"`, and the
  methodological note says CMB. Nusser deliberately used **LG**-frame redshifts (§4.3).
  Recommendation: CMB as primary, with LG as a Stage 12 robustness run. Changing the primary frame
  means editing `conventions.py`, so discuss it before anyone touches it.
  - **[2026-12-01] Decided: CMB is the primary frame; LG is a Stage 12 robustness run.** Reasons:
    `conventions.REFERENCE_FRAME` and the methodological note both say CMB, and Checks 0–3 put all
    three catalogs in one CMB system to rounding, using the published CMB-frame redshifts as they
    are. Nusser's LG choice is reproduced as a variant, not adopted: LG redshifts would mean
    rebuilding every position from heliocentric values with a second apex. `conventions.py` is
    unchanged. If Adi wants LG as primary, that reopens this decision (rule 1).

- **[2026-10-14] 2MASS positions:** build s_M with the *same* χ(z) and frame. The 2MRS velocities
  are **heliocentric only** (Stage 1 addendum).
  - **[2026-10-20]** Convert them with **Tempel's additive formula and the apex from Check 0**, so
    that s_M lands in Tempel's system. Never assume it already matches Tempel.
  - *Check 3:* cross-match 2MASS with Tempel inside the SDSS footprint and with CF4 by `pgc`.
    |s_M − s_T| and |s_M − s_V| for the matches should show no trend with cz or with the cosine
    to the CMB apex.

*Stage 3 result (notebook 14, library in `pipeline/sky_positions.py` and `pipeline/coordinate_checks.py`):*
Tempel, CF4 and 2MRS share one system (CMB frame, h⁻¹ Mpc, χ(z) at Ωm = 0.308, observer at the origin).

- **Check 0 passes:** the numbers above reproduce. Against the text above, CF4's formula *can* be
  determined: beyond cz ≈ 5,000 its `Vcmb − Vhel` is an exact additive dipole, 371.0 km/s toward
  (264.15°, 48.26°) with rms 0.29 km/s. That is 0.64° and 2.1 km/s from Tempel's apex.
- **Check 1 passes:** all 178,929 complete tracers agree to rounding. The incomplete groups number 752,
  not 750.
- **Check 2 passes on the frame** (`d_frame` flat in cz) **and on the group scatter.**
  - **[2026-11-02]** `d_frame`'s whole structure is the Check 0 apex difference. Subtracting the
    predicted (V_CF4 − V_Tempel)·n̂ match by match leaves a median of −0.01 km/s, and the cos θ_apex
    slope falls from −0.72 ± 0.05 to 0.02 ± 0.04 km/s. Its step in cos θ, not a straight line, is
    because ΔV is mostly perpendicular to the apex (0.64° × 370 ≈ 4.1 km/s, against 2.1 km/s along it).
  - Check 2 also found CF4's heliocentric velocities below Tempel's by an amount that grows with
    depth: −4.4 km/s per 10⁴ km/s over all matches, −14 km/s and −0.11 h⁻¹ Mpc at cz ≈ 28,500 for
    Tempel singletons. The cause is not identified.
  - **[2026-11-02] The offset depends on the sample, not only on depth**, so it is not a CF4
    redshift scale. Beyond cz 15,000, CF4 − Tempel `Vhel`, by Tempel `Ng` and by whether the galaxy is
    in 2MRS:

    | Ng | faint (not in 2MRS) | bright (in 2MRS) |
    | --- | --- | --- |
    | 1 | −8.5 km/s (7,400) | +0.9 (47) |
    | 2–5 | −5.7 (8,344) | +3.0 (201) |
    | 6–19 | −2.9 (1,823) | +4.3 (215) |
    | 20+ | +2.2 (187) | +3.5 (127) |

    The faint singletons are decisive (−8.52 ± 0.07 km/s). Each bright class on its own is only
    0.3–3σ from zero, but Check 3 establishes the bright side at 8–14σ: 2MRS − CF4 = −2.0 ± 0.24,
    −4.0 ± 0.44, −8.5 ± 0.59 km/s at cz 15,000–22,500, while 2MRS matches Tempel.
    Brightness and richness move together here, and CF4's `Vhel` is a Tully-group average, so this
    cannot tell a per-galaxy redshift source from CF4's group averaging. Settling it needs the CF4
    individuals table (Stage 8B). A split by distance method is inconclusive: FP-only and TF-only
    singletons agree below cz 10,000 (−1.7 and −1.4 km/s), and TF does not reach the depth where the
    offset grows.
  - The offset is far below what the estimator resolves in *position*. What remains open is its effect
    on *u* (Stage 12), so the mission stays open until it is accepted.
  - **[2026-11-10] Recommendation: close Check 2 on the Stage 12 radial-offset injection, and do
    not require its cause to be found.** If an injected δu(cz) of this size moves ζ₁ and ξ_Tu,1 well
    inside the band, the mission is closed. For scale: 14 km/s is small next to what a per-source
    zero point can do, since Stage 1's own limits allow 0.01–0.03 mag, and
    (ln10/5)·0.02 mag·25,000 km/s ≈ 230 km/s of coherent radial velocity. Finding the cause becomes
    optional (Stage 8B). The mission is not ticked here.
  - **[2026-12-01] Closed by decision, without finding the cause.** The offset (−2.5 to −14 km/s for
    the T velocity sample, notebook 14 §5) is small compared with the velocity error, and its
    position effect is bounded at ≤ 0.11 h⁻¹ Mpc, 4–5× below the inner bin. It is recorded as a
    known, unexplained CF4 − Tempel `Vhel` offset that depends on the sample. The Stage 12
    radial-offset injection stays as its quantitative confirmation: if the injected δu(cz) moves ζ₁
    or ξ_Tu,1 outside the band, Check 2 is reopened.
- **Check 3 passes:** 2MRS agrees with Tempel to rounding (≤ 0.01 h⁻¹ Mpc, no trend).
  - **[2026-11-02] 2MRS × CF4, corrected reading.** s_M − s_V stays within ±0.03 h⁻¹ Mpc apart from
    the deep bins. Its two trends are not the Check 2 offset, which would have the opposite sign
    (CF4 low makes 2MRS − CF4 positive):
    1. The cos θ_apex dipole (±0.02 h⁻¹ Mpc) is the apex difference, now seen over the whole sky.
       Subtracting (V_Tempel − V_CF4)·n̂ takes the `d_frame` cos slope from −2.61 ± 0.04 to
       0.02 ± 0.01 km/s.
    2. The cz trend is that same dipole leaking into cz, because the deeper CF4 groups lie nearer the
       apex: the median cos θ_apex rises from 0.1–0.3 below cz 12,500 to 0.66 beyond 25,000. After the subtraction, the `d_frame`
       cz slope falls from −1.42 to −0.04 km/s per 10⁴ km/s. What remains is in `d_cz_hel`, where CF4
       sits *above* 2MRS at depth (−2, −4, −8.5 km/s for 2MRS − CF4 at cz 15,000–22,500).
  - The 3,231 galaxies in all three catalogs confirm it. 2MRS − Tempel is flat at about −0.4 km/s,
    while CF4 − Tempel is +2.8 km/s at cz 15,000–20,000 and +8.1 at 20,000–30,000.
  - The notebook 14 text (§6 and the §7 verdict) still calls this "CF4's redshift drift" and is to be
    corrected.
- One CF4 center in SDSS (43 in the 2MRS mask) has cz ≤ 0 and no position. Stage 5 must drop it:
  26,302 → 26,301 for T and 38,003 → 37,960 for M.

**Lessons:**

1. **The published CMB-frame redshifts can be used as they are.** Tempel and CF4 both used the
   additive formula, and their apexes differ by ≤ 0.05 h⁻¹ Mpc in position. Fitting the dipole per
   cz bin identifies which formula a catalog used, which a single all-z fit cannot do.
2. **Tempel's h and Ωm are fixed to rounding, so they are not a choice.** s_T = `dc` × 0.678 and
   χ at Ωm = 0.308 everywhere on the data arm. MDPL2's cosmology belongs to the simulation arm only.
3. **The radius comes from `dc`, never from the member rows**, because 752 groups have members
   beyond the EDD clip. The same applies to any depth cut on Tempel: cut on `dc`, not on the
   row-mean `cz_cmb`, which is biased for those groups.
4. **CF4 is the catalog that does not agree to rounding.** Its `Vhel` offset from Tempel depends on
   the sample (faint low, bright high). Position effects are bounded at ≤ 0.11 h⁻¹ Mpc. A u effect
   is not yet bounded. Treat CF4's redshifts as the least certain of the three.
5. **A trend has to be checked for sign and for the sky's coverage before it is named.** The
   2MRS × CF4 cz trend looked like the Check 2 offset, but it had the opposite sign and was mostly the
   apex dipole projected through the changing sky coverage. Fitting the predicted apex term and
   splitting by sample are what settled both.
6. **Depth coverage differs sharply between the pairs.** T × CF4 is matched in depth, and both stop
   at the z = 0.1 clip. M × CF4 is not: about half its centers lie where 2MRS has almost no galaxies.

**[2026-11-02] Carried forward from Stage 3.**

- *Stage 4:* the Tempel randoms must reproduce the **sharp z = 0.1 edge** (s ≈ 293 h⁻¹ Mpc), which
  is the EDD clip, not the survey's own fall-off. 9,473 of the 26,302 T centers lie within 64 h⁻¹ Mpc
  of it. The 22 2MRS galaxies without a position leave the 2MRS sample, and its randoms treat them
  the same way.
- *Stage 5:* drop the velocity centers without a position (above).
- *Stage 6:* **decision for you and Adi, a depth cut for M.** Recommendation: cz < 10,000 km/s
  (12,077 centers) as the M primary, with all depths as a variant. **[2026-12-14] Decided
  (Stage 6):** no cut plus the three cz shells, for both fields.
- *Stage 8B:* find the cause of CF4's sample-dependent `Vhel` offset from the individuals table
  (each galaxy's cz against its SDSS or 2MRS redshift), and test whether the non-dipolar CMB
  correction of the CF4 groups below cz 5,000 (rms 51–76 km/s, i.e. 0.5–0.8 h⁻¹ Mpc) grows with a
  group's angular size. If it does, `Vcmb` is the right group average. That matters mostly for the M
  arm, whose centers are nearby.
- *Stage 12:* the CF4 redshift-offset injection test.
- *Notebook 14:* correct the §6 and §7 text on the CF4 offset, then re-execute (rule 11).
- **[2026-11-10]** The two Stage 8B questions above are now optional, not part of its Done when.
  The Stage 12 injection is folded into one general radial-offset δu(cz) injection, which also
  covers per-source zero points.

**Minor, for later stages:** Tempel's `den3` and `den10` are smoothed on 3 and 10 **Mpc**, which is
≈ 2.0 and 6.8 h⁻¹ Mpc. It matters only if they are ever used for splits.

**Done when:** Checks 0–2 pass with the numbers above, the radius histograms of the samples lie on
the same h⁻¹ Mpc axis, and the frame decision is written down. **[2026-10-14]** Check 3 passes as
well.

**Prompt to start it:**

```text
Start Stage 3 of docs/real_data_roadmap.md (put both catalogs in the same redshift-space
coordinate system). Read CLAUDE.md and that stage first, including the [2026-10-20] notes on
what Tempel did. Add H0_TEMPEL = 67.8 and Om0_TEMPEL = 0.308 to CosmologyConfig in
src/dvcorr/config/cosmology.py, next to the existing H0_CF4 (catalog metadata, not an adopted
cosmology; CosmologyConfig.h stays MDPL2's). Add a library function for chi(z) in h^-1 Mpc
(flat LCDM, Tempel's Om) and one that builds s_T (dc * Tempel's h = 0.678, never
conventions.HUBBLE_PARAM), s_V (chi(Vcmb/c), never fV or D) and s_M (2MRS heliocentric cz ->
CMB with Tempel's additive formula z_cmb = z_obs - v_p/c and the apex fitted in Check 0), all
in the CMB frame with the observer at the origin. Write tests for chi(z) and the conversions.
Run Checks 0-3 from the roadmap: the apex fits, dc rebuilt as the mean member chi(zcmb)
(expect rounding-level agreement except for the 750 groups with fewer rows than Ng), and the
pgc-match residuals at galaxy and group level against cz and against the cosine to the CMB
apex. Put the checks in a thin notebook (rule 11). Compare every number with the roadmap's
"measured" values, show me the plots, and say plainly whether the catalogs are in the same
coordinate system. Do NOT change conventions.REFERENCE_FRAME; if you think the frame should
change, stop and ask.
```

---

## Stage 4: Selection function and randoms  → `src/dvcorr/selection/` (currently empty)

<!-- roadmap
current: true
missions: |
  [ ] Double-correction audit: what each CF4 source's DM already contains, written down before any $S_k$
  [ ] Mangle mask cut to Tempel's cap and rasterized at nside ≥ 512; area difference from the galaxy-pixel estimate explained
  [ ] Shuffle and smoothed n(s) both run, one chosen as primary, the z = 0.1 edge kept
  [ ] Seeded, cached Tempel randoms; data/random n(s) and angular ratios flat
  [ ] Completeness tested: data/random angular ratio before and after weighting by the VAGC window
  [ ] 2MRS randoms from the same machinery
  [ ] CF4 randoms for each velocity sample (footprint and n(cz); Stage 4B builds its S_k from them)
  [ ] The random procedure is one library function that a mock can call on its own n(s); method and smoothing scale in config
-->

**What this stage is for.** Describe **where Tempel could have seen a group**, as opposed to where
groups actually are. The sky footprint gives the angular part, and the flux limit makes groups
rarer with distance, which gives the radial part. Both are encoded in a random catalog: points
with the same sky coverage and the same n(cz), but no clustering. Later, "density" means data
relative to randoms. Without randoms, the survey edges and the fall-off in distance would look
like a physical signal.

**[2026-11-10] Stage split.** This stage is now the **density randoms for T and M** only, and it
gates Stages 5 and 6. The velocity selection functions S_k and the Malmquist work moved to
**Stage 4B**, which runs in parallel and gates Stage 8B. Reason: the first data measurement should
not wait for the least-defined piece of the plan, or for the CF4 individuals table, which is not
downloaded. The two missions that moved (S_k for every velocity sample; the MDPL2 Malmquist test)
are Stage 4B's now.

Recommended approach: use randoms rather than Nusser's 1/φ weights, because the angular mask
matters here and 2MRS was nearly full-sky.

- **Angular [changed 2026-11-04]:** the real mangle mask (`lss_combmask.dr72.ply`), cut to Tempel's
  contiguous cap and rasterized at nside ≥ 512. It replaces the galaxy-built nside 64 footprint.
  An nside 64 pixel is 0.9°, about 3 h⁻¹ Mpc at s = 200, which is the size of the inner bins. Edge
  pixels count whole and bright-star holes are missed. Galaxies cannot define a finer map: the
  occupied area is 7,621 / 7,394 / 7,206 / 5,621 / 2,623 deg² at nside 32 / 64 / 128 / 256 / 512
  *(measured 11-04)*, because at about 40 galaxies per deg² the map runs out of galaxies. Two
  things to handle:
  - The VAGC file covers more than Tempel's cap: 10% of its randoms fall outside the Tempel
    region *(measured 11-04)*. Cut those away.
  - Tempel is DR12 and the mask is DR7, so some Tempel objects will fall outside it. In Howlett's
    SDSS catalog 2.8% do (`in_mask`). Map the Tempel objects that fall outside, and explain them.
- **Area [changed 2026-11-04]:** the target is the 7,221 deg² of the Martínez et al. (2009) mask,
  which Tempel et al. (2014) used (paper value, to verify). Tempel et al. (2017) say the main area
  is unchanged. It applies to the cut cap, because the whole VAGC mask covers 7,818.3 deg² *(summed
  from its polygons, 11-04)*. Keep both numbers, and show why they differ. The expected answer is
  that the 7,400–7,600 of Stage 1 is edge-pixel inflation: counting nside 64 edge pixels at half
  weight gives 7,176 deg² *(measured 11-04)*. A second difference needs explaining too. 89.8% of the
  VAGC randoms lie in the Tempel region, so the mask itself should cover about 7,020 deg² there,
  about 3% below 7,221. Inside whole pixels the randoms average about 3% below their mean density
  over the mask, so holes are a likely cause, and they would bring the figure back to about 7,220 if
  filled. That is an estimate from random counts. Measure it from the rasterized mask.
- **Stage 2's membership footprint [2026-11-04]:** Stage 2 selects CF4 objects with an nside 32
  footprint. Of those 26,303 groups, 190 fall outside an nside 64 galaxy footprint and 312 outside
  nside 128 *(measured 11-04)*. When the real mask lands, decide whether such objects stay as
  centers, and report any change to the 26,302. A center just outside the mask still has shells
  that overlap it.
- **Radial [changed 2026-11-04]:** "shuffle" and "smoothed" are two different methods. Use 20–50×
  as many randoms as data with either one, and take n(s) from the 179,681-tracer sample itself, not
  from the galaxies. The FoF linking length and the singleton fraction change with distance, though
  mildly: the singleton fraction goes from 0.71 to 0.74, and mean `Ng` from 1.85 to 1.62, between
  s = 20–100 and 250–295 h⁻¹ Mpc *(measured 11-04)*.
  - *Shuffle* copies the real radii. It keeps the z = 0.1 edge by construction, but it also copies
    real radial structure into the randoms, which removes true line-of-sight modes. That structure
    is well above the noise: 10.7% rms about a σ = 15 h⁻¹ Mpc Gaussian smooth, in 5 h⁻¹ Mpc bins over
    40 < s < 280, against 1.9% from Poisson *(measured 11-04; smoothing curvature inflates it)*. The
    cost should be largest nearby, where the cap holds the fewest modes. That is reasoning, not a
    measurement.
  - *A smoothed fit* carries no structure, but a poor fit creates fake features, and it softens the
    edge unless told not to. In the 5 h⁻¹ Mpc bin at s ≈ 297, the raw count is 101 and that Gaussian
    smooth gives 1,774 *(measured 11-04)*. Fit below the edge and keep the measured edge explicitly.
  - *Recommendation:* shuffle as primary, smoothed with a hard edge as the check, and quote the
    difference in ζ₁ as a systematic. The choice is made when the stage starts.
  - **[2026-11-10, adapted when merged with the 11-04 notes] The radial integral constraint.**
    Randoms whose n(s) comes from the data absorb real radial structure, so they suppress exactly
    the line-of-sight modes the dipole measures: shuffle absorbs all of it, a smoothed fit what is
    broader than its smoothing scale. In a ~7,200 deg² cap, with structures like the Sloan Great
    Wall, this is not negligible a priori. Fix: every mock (Stage 9) builds its randoms by the same
    procedure from its own n(s), so the suppression is in the templates. Stage 5's bridge test
    measures its size (randoms from the mock's own n(s) against randoms from the known true
    selection). The method and the smoothing scale go in config (rule 4), and the non-primary one
    becomes a Stage 12 variant.
- **Completeness [2026-11-04]:** all 653,897 polygons of `lss_combmask` have weight exactly 1
  *(measured 11-04)*, so it is not a completeness map. Completeness is in the sample window files,
  `window.dr72<sample>0.ply`, with weights such as 0.928. Tempel is DR12 and that weight is DR7, so
  test first: plot the data/random angular ratio before and after weighting by it, and weight the
  randoms only if the ratio gets flatter.
- **The tracer population changes with depth [2026-11-04].** The flux limit leaves only luminous
  groups far away, so b_T depends on s. Tracer density falls by 5.3× between s = 20–100 and
  250–295 h⁻¹ Mpc *(measured 11-04)*. Randoms correct the counts, not the bias. Stage 7 measures
  b_T by depth. Luminosity weighting is an option to decide with the advisor, and it needs
  magnitudes that our EDD table does not have (see "Not obtained" below).
- **Plots and what to look for:** data/random n(s) ratio flat at 1; data/random angular ratio map
  flat apart from Poisson noise, before and after completeness weighting **[2026-11-04]**; and
  n̄_T(s) in groups per (h⁻¹ Mpc)³. That last curve falls steeply because of the flux limit. If it
  does not fall, the sample is not what you think it is.
- Nusser's velocity-centered ζ only needs the **density** tracer's selection *for its
  normalization*. CF4 objects are the centers, and their selection only decides which centers
  exist. The mocks model that.
- **CF4 randoms [2026-11-04]:** build a random catalog for each velocity sample as well, with its
  footprint and n(cz). The methodological note asks for them: step 4 of its recipe (p12), and §6
  (p7) for calibrating "exact normalization and multipole mixing". Eq. 28 itself does not need them,
  because its denominators are realized pairs with the real CF4 objects. These randoms are S_k
  (below) in another form, so build the two once. Howlett's randoms already cover SDSS FP.
- **[2026-10-14] 2MASS randoms:** the same machinery applied to M. Its angular mask is the sky
  minus the Zone of Avoidance, and its radial selection is its own n(s), which is shallower than
  Tempel's. **[2026-11-04]** The mask already exists from its published definition: use
  `in_twomrs_footprint`, not the places where galaxies happen to be.
- **[2026-11-02] From Stage 3: the edge is sharp.** The Tempel field stops at the EDD file's
  z = 0.1 clip (s ≈ 293 h⁻¹ Mpc; a few groups reach 305 through clipped members), not at the
  survey's own fall-off. The CF4 centers in SDSS peak just inside it, and 9,473 of 26,302 lie within
  64 h⁻¹ Mpc of it. Randoms that soften this edge would turn the missing far-side volume into a fake
  line-of-sight dipole for a third of the centers. Check the data/random n(s) ratio in the last
  bins specifically. The 22 2MRS galaxies with cz_cmb ≤ 0 have no position, so leave them out of
  the 2MRS sample and its n(s) alike.

**[2026-11-10]** The subsection "[2026-10-14] Velocity-tracer selection and Malmquist bias" that
stood here moved, unchanged, to Stage 4B.

### [2026-11-03] External references for this stage, and how to use each

**[2026-11-10]** The items that serve the velocity selection and the Malmquist work (Howlett's
randoms as S_k, Howlett's mocks, and the CF4, Kourkchi, Boubel and Duangchan papers) moved to
Stage 4B. What stays here serves the density randoms.

Nothing online replaces our own Tempel randoms. Nobody publishes randoms for Tempel's groups,
and ours must stop at the EDD z = 0.1 clip in any case. What follows are **checks and ready-made
pieces**. Each data set sits in its own directory under `data/external/` (gitignored). Every paper
has a `.txt` twin with `=== page N ===` markers in `literature/`.

#### Data

- **NYU-VAGC dr72 angular randoms.** `data/external/nyu_vagc_dr72_random/lss_random-0.dr72.dat`,
  1,962,944 points from Zenodo record 10257229. This is Blanton's original NYU file; the NYU
  server itself did not respond. The columns are RA, Dec (deg), mangle polygon index, and a fourth
  column we have not identified. It is *not* polygon area, because it varies within a polygon, so
  leave it alone until it is identified. It covers the DR7 Legacy footprint, the "main contiguous
  area" Tempel used. **[2026-11-04]** The NYU page says these randoms have equal surface density
  (outside the bright-star mask), and that the polygon index refers to `lss_geometry`, not
  `lss_combmask` (636,921 and 653,897 polygons).
  *Use [changed 2026-11-04]:* an independent check of the rasterized mask and of its area. The cap
  holds 1.76 M of them, about 10× the tracers, which is too few for our randoms, so we still draw
  our own.
- **NYU-VAGC mangle mask [2026-11-04].** `data/external/nyu_vagc_dr72_mask/ascii/lss_combmask.dr72.ply`,
  the survey geometry, 367,947,292 bytes and 653,897 polygons, 7,818.3 deg². Complete and checked on
  2026-11-04, after an earlier download stopped at about a third of the file. All its weights are 1.
  Whether it already excludes the bright-star mask is still to be checked against `lss_bsmask`.
  To fetch it again: the server omits its intermediate certificate, so `curl` fails with exit 60. Fetch that
  certificate from the URL in the server's certificate, verify it against the system roots, and
  pass the bundle with `--cacert`. Do not use `-k`. Base URL:
  `https://sdss.physics.nyu.edu/lss/dr72/ascii/`.
  *Use:* the angular selection of the Tempel randoms.
- **NYU-VAGC window, for completeness [2026-11-04, not downloaded].** `window.dr72<sample>0.ply`,
  about 90 MB, in `https://sdss.physics.nyu.edu/lss/dr72/<sample>/0/lss/`. Its polygon weights are
  the completeness. `bright` and `safe` stop at r = 17.6, while `full` and `all` allow 20, with the
  limits by position in each `mregion` file. Choose the sample that fits Tempel's r < 17.77 when the
  completeness test is run.
- **Howlett+ 2022 SDSS peculiar-velocity catalog**, Zenodo record 6824749 v1.1.0, in
  `data/external/howlett2022_sdss_pv/`. It is the source of CF4's SDSS FP subsample: CF4 Table 1
  (p25 of 2209.11238) lists "sdss 34045, Howlett et al. (2022)".
  - `SDSS_PV_public.dat`: 34,059 early-type galaxies, z_cmb < 0.1. Columns are described in
    `data_description.pdf`. It already carries **Tempel 2017 group IDs** (`IDgroupT17`,
    `NgroupT17`, `zcmb_group`; 0 means ungrouped). 15,178 of its 15,439 groups are in our
    `SDSS_Tempel.csv`, and `Ng` agrees for every one of them. It also has `in_mask`, with the VAGC
    mask (33,121 inside, 938 outside), `nbar` (h³ Mpc⁻³), and skew-normal log-distance PDFs:
    `logdist_corr`, `_err`, `_alpha`. The `_corr` set is the preferred one, but its zero point
    should be set at group level.
  - `SDSS_randoms_public.dat`: 4,000,000 randoms (RA, Dec, z_cmb, nbar). They were built with the
    method we plan for Tempel: mangle angular randoms in the VAGC mask, with redshifts drawn from a
    smoothed spline fit to the data's n(z) (§2.6, p6 of 2201.03112).
  - *Use 1, ready-made $S_k$:* **[2026-11-10]** moved to Stage 4B.
  - *Use 2, method template:* compare its data/random n(z) with ours for Tempel. The two samples
    share sky and depth, so the edge behaviour near z = 0.1 should look alike. A softer edge in
    our randoms than in theirs is a warning sign (see the 2026-11-02 note above).
  - *Use 3, cross-checks for Stage 8B:* compare its `logdist_corr` with CF4's SDSS distance
    moduli, galaxy by galaxy, to see CF4's zero-point recalibration. Its `IDgroupT17` lets us
    check, independently, how CF4 assigned these galaxies to groups.
  - **Mocks:** `mocks.tar.gz`, the 2,048 mocks (downloaded and checked 2026-11-04). **[2026-11-10]**
    moved to Stage 4B, with the checksum and the curl line.

#### Papers (`literature/<arXiv id>.pdf` + `.txt`)

| Paper | Where | Use in this stage |
| --- | --- | --- |
| Branchini+ 2012, `1202.5206` | p4, eqs. 9–10, Fig. 1 | The 2MRS selection Nusser used: dN/ds = A S(s) s², with S from the F/T estimator (eq. 10). The curve is not tabulated. Compare its shape with our 2MRS n(s), or apply eq. 10 to our 2MRS file. Their sample is semi-volume-limited, so expect differences in shape, not identical curves. |
| Lavaux & Hudson 2011 (2M++), `1105.6107` | p2, §2.4, p9 | Precedent for our footprint recipe: they sample the VAGC `lss_combmask.dr72.ply` onto HEALPix at nside 512, and build the 2MRS mask and completeness maps. Their mask files themselves are on VizieR, which was unreachable. **[2026-11-04]** Optional cross-check on the 2MRS n(s): their K-band LF, α = −0.94, M* − 5 log h = −23.28 (paper value, to verify). It was fitted at K < 11.5, \|b\| > 10, not our K ≤ 11.75. |
| Howlett+ 2022, `2201.03112` | p3 (cuts table), p6 §2.6 (randoms) | How the SDSS FP selection and its randoms were made (see above). |

**[2026-11-10]** The rows for Tully+ 2023 (CF4), Kourkchi+ 2020, Kourkchi+ 2022, Boubel+ 2025 and
Duangchan+ 2026 moved to Stage 4B.

#### Not obtained, still worth having

- **Tempel 2017 galaxy table from VizieR** (J/A+A/602/A100). Its `dist_edge` column (comoving
  distance to the survey-mask border) and its `lam`, `eta` columns are missing from our
  `SDSS_Tempel.csv`. `dist_edge` is the best independent test of our footprint *edges*: galaxies
  our HEALPix map puts near the boundary should have small `dist_edge`. CDS
  (`cdsarc.cds.unistra.fr`) timed out from this machine on 2026-11-03, even outside the sandbox,
  and the Harvard mirror returned 502. Try again with
  `curl -O https://cdsarc.cds.unistra.fr/ftp/J/A+A/602/A100/ReadMe` and take the galaxy table
  it lists. **[2026-11-04]** Tempel 2017 (p12) also names `cosmodb.to.ee`, but that host did not
  resolve from this machine on 2026-11-04. This full table would also supply the magnitudes that
  luminosity weighting needs.
- **Papers, to download [2026-11-04]:** Hoffman+ 2024 (`2311.01340`, the BGc treatment of lognormal
  bias), Strauss & Willick 1995 (bias taxonomy), Tempel+ 2014 (`1402.1350`, the 7,221 deg²), and
  Martínez+ 2009 (the mask behind it). Read the first two, along with Tully+ 2023 and Kourkchi+ 2020,
  before designing the correction.

#### Generate ourselves [2026-11-04]

- The Tempel randoms: no public catalog exists for Tempel's groups and singletons clipped at the
  EDD z = 0.1.
- The radial n(s) of that sample.
- The S_k and the randoms of the combined CF4 groups, which nobody publishes. Take each source's
  magnitude limits and scatter from its paper, and never invent them.

**Done when:** both ratio plots are flat, and the random catalog is cached (rule 7) and reproducible
from a seed. **[2026-10-14]** M has its randoms as well, every velocity sample has an S_k, and the
MDPL2 Malmquist test recovers the true ζ₁. **[2026-11-04]** The double-correction audit is written
down, the velocity samples have their randoms, and the angular ratio map is shown before and after
completeness weighting. **[2026-11-10]** Superseded in part: the audit, the S_k and the Malmquist
test are Stage 4B's now. This stage is done when the T and M ratio plots are flat (the last bins
before the z = 0.1 edge included), the angular ratio map is shown before and after completeness
weighting, the T, M and CF4 random catalogs are cached and reproducible from a seed, and the random
procedure is a library function that a mock can call on its own n(s).

**Prompt to start it:**

```text
Start Stage 4 of docs/real_data_roadmap.md (density randoms for T, M and the CF4 velocity samples).
Read CLAUDE.md, docs/advisor_notes.md, docs/architecture.md (the selection/ entry) and that stage
first, including the [2026-11-02] note on the sharp z = 0.1 edge and the [2026-11-10] notes on the
stage split and the radial integral constraint. The S_k and Malmquist work is Stage 4B; do not
start it here.
Check that data/external/nyu_vagc_dr72_mask/ascii/lss_combmask.dr72.ply is complete. Then implement
in src/dvcorr/selection/: the mangle mask cut to Tempel's cap and rasterized at nside >= 512, the
radial selection n(s) of the 179,681-tracer sample, and a seeded random catalog (size factor, n(s)
method and smoothing scale in config). Write the random procedure as one function that takes a
tracer sample and returns its randoms, so the Stage 9 mocks can call it on their own n(s). Compare
shuffle with smoothed n(s) with a hard edge, recommend a primary, and ask me to choose. Give the
random draw its own seed and extend the seed-allocation test.
Cache the randoms (rule 7). Notebook: mask map and area (explain 7,221 against the galaxy-pixel
estimate), data/random n(s) ratio (look at the last bins before the edge specifically),
data/random angular ratio map before and after completeness weighting, and nbar_T(s) vs distance.
Tell me what each plot should look like if the randoms are right, and whether ours do. Report any
change to the 26,302 centers. Update the architecture.md index line.
Then do the same for the 2MASS density field, using in_twomrs_footprint, and build the randoms of
each CF4 velocity sample.
```

---

## Stage 4B [2026-11-10]: Velocity selection and Malmquist bias  → `src/dvcorr/selection/`

<!-- roadmap
missions: |
  [x] Double-correction audit: what each CF4 source's DM already contains, written down before any $S_k$
  [ ] A selection function $S_k$ for every velocity sample (CF4 groups; each Phase B source)
  [ ] MDPL2 test: true against biased $u$, objects at redshift positions, injected scatter matching eDM per source; the shift in $\zeta_1$ against its error bar
  [ ] Recommendation brought to Adi: a correction only if the shift is not small
  [ ] If a correction is built: scheme chosen with Adi, and the corrected $\zeta_1$ recovers the true one on MDPL2
-->

**What this stage is for.** Decide whether the CF4 velocities need a Malmquist correction before
the source-by-source comparison of Stage 8B, and build one only if they do. It runs in parallel
with Stages 5–8 and gates Stage 8B, not the first data measurement (Stage 6). It was split out of
Stage 4 on 2026-11-10, so that the first measurement is not blocked by the least-defined piece of
the plan or by the CF4 individuals table, which is not downloaded.

### [2026-10-14] Velocity-tracer selection and Malmquist bias

*(Moved here from Stage 4 on 2026-11-10, carrying the 2026-11-04 and 2026-11-11 additions: the
double-correction audit, the K22 caveat and the corrected σ_d. The [2026-11-10] notes below
tighten the mechanism and reorder the work.)*

The advisor wants the velocities corrected for Malmquist bias with a selection function. That is a
second, separate use of selection: it does not normalize ζ, it **removes a bias from u itself**.

**[2026-11-04] First step: the double-correction audit.** CF4's distance moduli are already partly
corrected. For each source, write down what is already inside DM before designing any S_k. A
correction applied on top of these would count the same bias twice.

**[2026-11-11] The audit, done.** CF4 merges subsamples by changing **zero points only**. In CF4's
words, "we do not make relative changes in moduli within a subsample" (p5). The same holds for FP
(p12), SBF (p15), SN Ia (p16), and the global −0.138 mag shift (eq. 8, p23). So any bias correction
inside a modulus comes from that subsample's own paper, and CF4 adds none when it merges. "Centers"
counts the 26,302 Stage 2 centers whose group has that method (`N*` > 0; 25,808 use one method
only). Pages are Tully+ 2023 (`2209.11238`) unless another paper is named.

| CF4 method → subsample (N, CF4 Table 1 p25) | Centers | Already inside DM | Where | Status |
| --- | --- | --- | --- | --- |
| FP → sdss (34,045, Howlett+ 22) | 22,616 FP in all; nearly all SDSS inside the cap | A truncated-Gaussian likelihood. Each candidate log-distance ratio η is divided by f_n(η), the fraction of the FP that would pass 10 ≤ m_r ≤ 17 at that distance. The prior on η is flat, so there is no density field and no r² term in eq. 21, although the text (p13) says f_n also reflects "more volume". Mocks show it unbiased against z (Fig. 10). The group-richness bias is removed by fitting separate FPs by richness | CF4 p11; Howlett p10 eq. 16, p12 (flat prior), p13 eq. 21–23, p14 Fig. 10, p16 §5.3 | Verified |
| FP → 6dfgsv (7,099, Qin+ 18) | ≈ 0 (δ < 0) | PDF normalization redone with an ad hoc J < 13.38, not the nominal 13.65, tuned in 128 mocks until H(cz) is flat and the bulk flow is recovered. The cause of the mismatch is "unclear" (p10). The morphology (M-type) trend is refitted | CF4 p8–11, Figs. 4–6 | Verified. Whether the normalization has a volume term is not stated (Springob+ 14 not local) |
| FP → smac, enear, efar (689 / 447 / 696) | few | Zero point only, plus 3.5σ rejection | CF4 p11–12 | Nothing stated. Source papers not local |
| TF → cf4 (9,323, **Kourkchi+ 2022 BTFR**) | 3,711 TF in all | Not K20b: CF4 says the K20b distances "are affected by a bias" (p4) and replaces them with the baryonic TFR. The H I flux-limit bias is removed with a pseudo gas mass, log M̃_HI = log M_HI − C_adj V_ls, with C_adj ≈ 5.6 × 10⁻⁵ per km/s. The fit is inverse, with residuals along linewidth, to limit Malmquist bias. Mocks show the adjustment recovers the input distances | CF4 p4, p25; K22 (`2201.13023`) p4 eq. 7, p6–7 §2.5, p8 eq. 9 | Verified. **Caveat below** |
| TF → 2mtf (1,712) | (in the 3,711) | The K20b §5 adjustment for the trend with redshift; velocities below 2,000 km/s rejected | CF4 p5; K20b p29 | Verified |
| TF → cf2, sfi, spitzer, flat (4,014 / 3,938 / 2,202 / 546) | (in the 3,711) | Zero point only. `flat` passes the constancy test for H_i | CF4 p5–7 | Nothing stated |
| SN Ia (15 subsamples, 1,008) | 327 | Zero points only. "Selection cuts differ between programs" | CF4 p16 | Nothing stated. Whether Pantheon+'s BBC bias corrections came along is unchecked |
| SBF (optical, IR) (480) | 67 + 18 | Zero points only | CF4 p14–15 | Nothing stated |
| SN II (de Jaeger, 94) | 23 | Nothing described | CF4 p16 | Nothing stated |
| Calibrators: TRGB, CPLR, maser | 132 (`Nc`) | They set the absolute scale and are not shifted | CF4 p20–23 | Not tracers to correct |

The old draft of this table cited Kourkchi+ 2020's B_λ(DM) for TF. That describes the superseded K20b
distances, not CF4's.

**What no modulus contains.** No source has an inhomogeneous term (a prior that uses the density
field). Bias from the conversion is not in any modulus either. It arises when DM is turned into u and
is handled by our ln ramp, which assumes symmetric errors in ln d. Howlett's PDFs are skewed, and
how CF4 reduced each skew-normal PDF to one modulus is not stated.

**K22 caveat [2026-11-11, our derivation, not in the paper].** The adjustment uses each galaxy's own
*observed* V_ls, which contains its peculiar velocity. The mocks were pure Hubble flow (K22 p6,
step 1), so they could not see the consequence. A galaxy with true u gets an extra −C_adj u in
log M̃_HI, which moves its inferred log d by +½ f_g C_adj u, where f_g is the gas share of its baryonic
mass. The measured u is then damped by a factor of about 1 − (ln 10 / 2) C_adj f_g cz. That is about
10–20% at cz = 10,000 km/s for f_g = 0.15–0.3. It shrinks real velocities toward zero rather than
offsetting them. K22 notes that distant targets are mostly stellar-dominated, which limits it. Test:
the TF-versus-FP velocity slope in the 415 centers with more than one method, and the TF-only
Stage 8B run.

**[2026-11-04] Which bias is left? Open question for the advisor (see the advisor notes).** Our
positions are at redshift, as Nusser's were, so classic inhomogeneous Malmquist bias from placing
objects at their measured distance largely does not arise. The limit is small scales: Nusser (p5)
says the redshift-space version survives on "a few Mpc", and our inner shells reach that scale. Two
things remain:

- (a) Selection bias at fixed cz.
- (b) Lognormal bias. The Watkins–Feldman part of our ln ramp is designed to handle it. It assumes
  symmetric log-distance errors, and Howlett's PDFs are skewed (median `logdist_corr_alpha` −0.55,
  *measured 11-04*). For comparison, Hoffman et al. 2024 treat this bias with BGc.

Strauss & Willick 1995 is the reference for the taxonomy.

- **The mechanism.** A distance indicator scatters log-distance by σ_d: ~0.1 dex for FP and TF;
  take the per-source value from the CF4 eDM columns **[corrected 2026-11-04, was 0.2 dex]**. Median
  eDM/5 in `CF4_Groups.csv` is 0.102 for FP, 0.082 for TF, 0.030 for SNIa, and 0.017–0.042 for SBF, and
  Howlett's PDFs give 0.092 dex, or 23.6% *(measured 11-04)*. `eDM_FP` merges SDSS and 6dFGS, so
  splitting those two needs the individuals table.
  The objects that scatter one way are not balanced by those that scatter the other way, for
  two reasons. One is that the survey's selection (flux, size, depth) cuts off one side. The other
  is that the number of objects along the line of sight changes with distance (r² n(r), and the
  local density gradients). So at a fixed cz, the measured u is biased. Because the bias depends
  on the selection, **each CF4 source has its own**. An uncorrected bias that differs between
  sources would make the Stage 8B comparison fail for reasons that have nothing to do with
  cosmology.
- **Do.** Build a selection function S_k(cz, n̂) for each velocity sample k (the CF4 groups, and
  each source in Phase B) from its n(cz) and its sky coverage. Then implement one correction scheme,
  chosen with the advisor (see the open questions in the advisor notes). One option is a per-object
  correction from S_k, homogeneous or inhomogeneous with the T/M density field. The other is a
  forward model in the Stage 9 mocks. **[2026-11-04]** Whichever is chosen, it corrects only what
  the audit shows is still missing.
- **Validate on MDPL2 first.** Take a carved sphere, give the halos log-normal distance errors at
  each source's σ_d, apply S_k, and run ζ₁ on the true u, the biased u and the corrected u. The
  corrected curve must return to the true one within noise, and the biased one shows the size of
  the effect. **[2026-11-04]** Check that the injected scatter matches the data's eDM distribution
  per source.

### [2026-11-10] The mechanism, tightened

This refines the mechanism bullet above and supersedes its "so at a fixed cz, the measured u is
biased" as the whole story.

- **Positions are redshift-space** (a frozen convention). So the classical distance-space Malmquist
  bias, homogeneous or inhomogeneous, does not enter the pair geometry. That is why Nusser placed
  objects at their redshifts. What remains is **selection bias on the distance estimate at fixed
  redshift**.
- CF4's sources already carry such corrections: 6dFGSv re-normalized with J < 13.38, the H I
  flux-bias adjustment of the K22 BTFR, Howlett's FP fit (see the audit above and the references
  below). A second correction risks correcting twice. *(Fixed when merged: the review's text named
  Kourkchi's residual TF bias, i.e. K20b, which the 2026-11-11 audit shows CF4 superseded.)*
- A purely radial bias δu(cz) moves the **monopole**. It enters the dipole only through the
  realized line-of-sight asymmetry of the density around the centers, which is zero in the mean
  once the randoms remove the window. So it adds scatter, not a first-order bias.

### [2026-11-10] The work, reordered

1. Build S_k(cz, n̂) for each velocity sample (as above), from the CF4 randoms of Stage 4, so the
   two are built once. For CF4's SDSS FP source, Howlett's randoms are S_k ready-made (below).
2. **Run the MDPL2 test first:** true u against biased u, with CF4-like σ_d and selection and the
   objects at their redshift positions. Measure the shift in ζ₁ against the error bar.
3. **Recommendation to bring to Adi:** build per-source S_k corrections only if the shift is not
   small. It is the advisor's request, so this is his call.
4. If a correction is built, choose the scheme with Adi (per-object from S_k, or forward-modelled
   in the Stage 9 mocks) and show on MDPL2 that the corrected ζ₁ returns to the true one.
5. If ξ_Tu,1 becomes a primary statistic (see the scope note in "The advisor's plan"), the S_k
   also give the velocity-tracer randoms that ξ_Tu needs for its window.

**Open questions for Adi.**

- Given that positions are in redshift space and CF4's sources carry their own corrections, is a
  further correction wanted at all, or only if the MDPL2 test shows a shift that is not small?
  (Recommendation: the latter.)
- Per-object correction or forward model? Homogeneous only, or inhomogeneous with the density
  field? (Carried from `advisor_notes.md`, 2026-10-14.)

### External references for this stage (moved from Stage 4 on 2026-11-10)

- **Howlett+ 2022 SDSS PV randoms**, `data/external/howlett2022_sdss_pv/SDSS_randoms_public.dat`
  (described in Stage 4). *Use 1, ready-made $S_k$:* these randoms *are* the selection function of
  the SDSS FP velocity sample, both angular and radial. In the Malmquist step they serve directly
  as $S_k$ for CF4's SDSS FP source, and in Phase B (Stage 8B) for that source alone. Only CF4's
  groups and the 6dFGSv/TF sources need $S_k$ built from scratch. **[2026-11-04]** This $S_k$
  describes the sample, for example in mocks. It does not justify a second correction, since these
  PDFs already encode the selection (see the audit above).
- **Mocks [changed 2026-11-04]:** `mocks.tar.gz`, 2,048 mocks with true and observed FP
  parameters, 10,643,218,721 bytes. They live on the larger disk, through the symlink
  `data/external/howlett2022_sdss_pv_mocks`. Complete and checked on 2026-11-04: size and MD5
  (`9ba3e8876f6f08a2af00d30cbf1c6cd9`) match Zenodo and `gzip -t` passes. Not yet unpacked. They
  are the natural external test for the Malmquist correction (Stage 9): the correction should take
  the observed logdist back to the true one. To fetch again, use
  `curl -L -C - -o mocks.tar.gz https://zenodo.org/api/records/6824749/files/mocks.tar.gz/content`.
  Use this record, because Zenodo 6640513 is the superseded v1.0.0.

| Paper | Where | Use in this stage |
| --- | --- | --- |
| Tully+ 2023 (CF4), `2209.11238` | p9–11 (6dFGSv), p11 (SDSS FP) | $S_k$ for 6dFGSv: CF4 re-normalized its Malmquist correction with **J < 13.38** (formerly 13.65). So $S_k$ = the 6dF footprint × J < 13.38. **[2026-11-04]** That correction, and the morphology one, are already in the moduli, so this $S_k$ describes the sample and is not a second correction. |
| Kourkchi+ 2020 (CF4-TF), `2009.00733` | p16–19, §3.2, Table 3 | Residual Malmquist bias of the TF sample, $B_\lambda(\mathrm{DM}) = 0.01\sum_n B_n(\mathrm{DM}-31)^n$ per band (r, i, z, W1). **[changed 2026-11-11]** It describes the K20b distances, which CF4 superseded with the K22 BTFR (CF4 p4). It is neither a correction nor a check for CF4's TF moduli. Only its §5 2mtf adjustment survives into CF4 (CF4 p5). |
| Kourkchi+ 2022 (CF4 BTFR), `2201.13023` **[added 2026-11-11]** | p4 eq. 7, p6–7 §2.5, p8 eq. 9 | The source of CF4's main TF subsample. Its H I flux-bias correction (the pseudo gas mass) is already in the moduli. See the audit's K22 caveat: the correction uses the observed V_ls. |
| Boubel+ 2025, `2504.10589` | whole paper | Correction scheme option A for the advisor: selection inside the TF likelihood, with Malmquist and Eddington bias handled jointly. |
| Duangchan+ 2026 (A&A), `2507.22236` | p2–6 | Correction scheme option B: forward modelling with 64 mocks that copy CF4's selection *per subtype*, in position and magnitude, followed by a simulation-based correction. Their finding: incompleteness amplifies the flow beyond about 160 h⁻¹ Mpc. Their per-subtype mock construction is a template for our MDPL2 Malmquist test. We found no public mocks or code; Zenodo 16929459 holds only a talk. |

**Done when:** every velocity sample has an S_k; the MDPL2 test has measured the shift in ζ₁ from
the biased u against the error bar; Adi has decided, on that number, whether a correction is
built; and, if it is, the corrected ζ₁ recovers the true one on MDPL2 before any corrected real
velocity is plotted.

**Prompt to start it:**

```text
Start Stage 4B of docs/real_data_roadmap.md (velocity selection and Malmquist bias).
Read CLAUDE.md, docs/advisor_notes.md and that stage first, including the [2026-11-10] notes on
the mechanism (positions are redshift-space; CF4's sources carry their own corrections), the
2026-11-11 double-correction audit table and its K22 caveat, and the reordered work. Build a
selection function S_k(cz, n-hat) for each velocity sample in src/dvcorr/selection/, from the
Stage 4 CF4 randoms (use Howlett's SDSS randoms for the SDSS FP source). Then run the MDPL2
test before anything else: a carved sphere, objects at redshift positions, CF4-like sigma_d and
selection with injected scatter matching eDM per source, zeta_1 on the true u against the biased
u, with its error bar. Report the shift per
bin and in sigma, and the monopole shift separately (rule 6). Do NOT build a correction yet:
tell me whether the shift is small, and wait for my decision with Adi. Any correction covers only
what the audit shows is still missing. Seeds and config values as usual (rules 4, 7).
```

---

## Stage 5: Move the estimator from the box to the sky  → `notebooks/15_sky_estimator_validation.ipynb`

<!-- roadmap
missions: |
  [ ] Masked-sky normalization written out and agreed (reduces to Nusser eq. 24), with per-center weights, and per-center normalization against a ratio of sums decided
  [ ] Sky estimator built on the existing per-center shell sums, no fork, taking per-center weights
  [ ] Bridge test: masked MDPL2 reproduces the full-box result, as a pytest test
  [ ] Bridge test with randoms from the mock's fitted n(s) against randoms from the true selection: radial-integral-constraint suppression measured
  [ ] Sky sign gates ($\zeta_1 > 0$, $\xi_{Tu,1} < 0$) and the velocity-shuffle null pass
  [ ] Notebook 15: full box against masked, with and without randoms
  [ ] Velocity centers without a position dropped (26,302 → 26,301 for T, 38,003 → 37,960 for M)
-->

**What this stage is for.** Make Nusser's estimator work on a **partial, non-uniform sky**, and
prove it gives the right answer **before** it touches real data. In the box, the expected number
of neighbors in a shell was n̄V_b. On the sky, the shell is cut by the footprint and thinned with
distance, so the randoms supply that expectation. The proof uses MDPL2: put a mask on the box, run
the new estimator, and check that it reproduces the full-box answer you already trust.

The masked version of Nusser's eq. 24:

  ζ^V_b = (1/N_v) Σ_α u_α · [ Σ_{β∈b} μ_αβ − α_R Σ_{q∈b} μ_αq ] / [ α_R Σ_{q∈b} 1 ],
  where α_R = N_data / N_random.

The random term removes the false dipole that a lopsided window creates, and the denominator is
the *expected* count under the selection. In the full-sky, uniform-selection limit this reduces
exactly to eq. 24. ζ^M uses the realized count in the denominator, plus the same random
μ-correction. Reuse `estimators/shell_dipole.py` (the per-center shell sums, `real_y10`, and the
r = 0 exclusion) by calling it on the data tracers and on the randoms. Do not fork it.

**Bridge test (the most important check in the roadmap):** carve MDPL2 around an observer, apply
the SDSS mask and a Tempel-like n(s) to the halos, and run the sky estimator with randoms. It must
reproduce the full-box `velocity_centered_shell_dipole` to within noise. Then turn the random
correction off and watch it fail. That failure shows you what the window does. Run the
group-centered ξ_Tu alongside; it must come out as ≈ −ζ. **[2026-11-04]** There the CF4 objects are
the shell neighbours: the note's eq. 28 needs only the Tempel randoms, and its normalization and
multipole mixing are calibrated with the CF4 randoms from Stage 4.

**Sign gates on the sky:** a toy infall around real Tempel positions, observed at real CF4
positions, must give ζ₁ > 0 and ξ_Tu,1 < 0. A velocity shuffle must give a dipole consistent with
zero.

**[2026-11-02] From Stage 3:** `sky_positions` flags objects whose CMB-frame redshift is ≤ 0 with
`has_position = False` and NaN coordinates instead of dropping them. The sky estimator's input step
drops them explicitly as velocity centers (1 for T, 43 for M), since no shell can be centered there,
and says how many it dropped. A NaN must never reach the shell sums.

**[2026-11-10] Weights, the normalization choice, and two more bridge checks.**

- **Weights.** With no cz cut the estimator must take a weight per velocity center (see "What the
  no-cz-cut decision changes downstream"). The weighting scheme itself is a decision for you and
  Adi, made on mocks. The estimator only has to accept any w_α, with w = 1 reproducing the formula
  above. **[2026-12-14] Decided: w = 1** (notebook 18). The estimator still accepts any w_α, which
  keeps the weighted variants open for Stage 12.
- **Per center or ratio of sums.** The formula above normalizes each center by its own expected
  count. Where n̄_T(s) is small (deep centers, near the z = 0.1 edge) that count is small and the
  center gets a very large effective weight. The alternative is a ratio of sums over all centers
  (Σ w u · μ-sum over Σ w · expected count). **Decision for you and Adi**, taken together with the
  weights. Recommendation: the ratio of sums, because it keeps the weights doing what they say and
  cannot be dominated by a few centers in a thin shell; check on the bridge test that it reduces to
  eq. 24 in the uniform limit. The "written out and agreed" mission covers this choice.
  **[2026-12-14] Decided: the ratio of sums**, as one normalization for every estimator whose
  expected count comes from randoms (ζ^M and ξ_Tu use realized counts and are not affected). Known
  cost: it weights centers by E_α,b. On notebook 18's masked mocks its total std(A) was 0.228,
  against 0.142 per center, while its own normalization error was the smaller of the two (0.036
  against 0.042). See [advisor_notes.md](advisor_notes.md), 2026-12-14. The mission stays open until
  the formula is written out in this stage.
- **The radial integral constraint (from Stage 4).** Run the bridge test twice: with randoms drawn
  from the mock's own fitted n(s) (the procedure used on data) and with randoms from the known true
  selection. The difference is the suppression of line-of-sight modes, measured.
- **ξ_Tu on the sky.** The group-centered ξ_Tu that runs alongside is normalized by realized pair
  counts, but its window dipole comes from how the velocity tracers are distributed around each
  group. On the bridge test the velocity tracers are a known MDPL2 selection, so their randoms are
  available. On data they need Stage 4B's S_k (see the scope note in "The advisor's plan").

**Done when:** the bridge test and both sky sign gates pass as `pytest` tests, and the notebook shows
the curves with and without the random correction. **[2026-11-10]** Also: the estimator takes
weights, the normalization choice is agreed, and the fitted-n(s) against true-selection bridge run
has measured the radial-integral-constraint suppression.

**Prompt to start it:**

```text
Start Stage 5 of docs/real_data_roadmap.md (move the estimator from the box to the sky).
Read CLAUDE.md, the docstrings of src/dvcorr/estimators/shell_dipole.py and
src/dvcorr/pipeline/velocity_centered.py, and that stage first, including the [2026-11-10]
notes and the "What the no-cz-cut decision changes downstream" section, and the 2026-12-14
entry of docs/advisor_notes.md. Before coding, write out the masked-sky normalization decided
there: a single ratio of sums over all centers, with per-center weights w_alpha (w = 1 on
data, but the estimator accepts any w), and how it reduces to Nusser eq. 24 in the full-sky,
w = 1 limit; wait for my OK. Then implement it by reusing the existing
per-center shell sums (data pass + random pass), never by editing signs or forking the
estimator. Add tests: the sky sign gates (zeta_1 > 0, xi_Tu,1 < 0 on a toy infall at real
Tempel/CF4 positions), the velocity-shuffle null, and the MDPL2 bridge test (masked sky
estimator vs full-box result). Run the bridge test with randoms from the mock's fitted n(s)
and with randoms from the true selection, and report the difference. Notebook 15 shows: full
box vs masked with randoms vs masked without randoms, dipole and monopole as separate figures
(rule 6), default binning (rule 10). Ask me before any long full-catalog run. Use the reviewer
agent on the finished diff.
```

---

## Stage 6: First measurement on real data  → `notebooks/16_first_data_dipole.ipynb`

<!-- roadmap
missions: |
  [ ] $\zeta^V$ and $\zeta^M$ with their monopoles for T × CF4 groups, default binning
  [ ] The same for M × CF4 groups
  [x] Depth cut for the M velocity centers decided with the advisor
  [ ] Nusser's linear 7 h⁻¹ Mpc binning, after confirming its edges
  [ ] Linear-theory overlay; sign, shape and amplitude against theory written down
  [ ] With and without the Malmquist correction, only if Stage 4B builds one
  [ ] $z_{\rm eff}$ of each weighted sample stated
-->

**What this stage is for.** This is the first look at the real signal: Nusser's Fig. 2 top panel,
built from Tempel × CF4. The error bars and mock bands come later. The questions here are only
whether the curve has the right sign, the right shape and roughly the right size, and whether the
monopole looks healthy.

- ζ^V and ζ^M, each with its monopole, as separate figures (rule 6).
- **Binning (rule 10):** run the default √2 log ladder to 64 *and* Nusser's linear 7 h⁻¹ Mpc bins
  (0–63, 9 points) for the direct overlay. The Nusser binning departs from the default, so its
  edges are stated and confirmed before the run.
- **What right looks like:** a positive dipole in Nusser's orientation, rising to a peak at
  ~10–20 h⁻¹ Mpc and then declining. The y-axis of Nusser's Fig. 2 spans 0–40 km/s. Your
  amplitude should scale roughly as b_T / b_2MRS, with b_2MRS = 1.12 (Nusser §5). Overlay
  `dvcorr.theory.xi_udelta_dipole` with Planck f and σ8. At r ≳ 20 the data should follow it,
  with the redshift-space boost b → b + 3f/5.
- **What wrong looks like:** a negative dipole (orientation bug; go back to the gates); a dipole
  that grows with r (the window is not corrected); a dipole of hundreds of km/s (normalization,
  usually a missing α_R).
- The flow-signed monopole sits near ⟨|u|⟩, which is noise-dominated here, at hundreds of km/s.
  That is expected. The signed leakage from `per_center_u` should stay small. Split it by R to
  see the finite-distance term (note §7.2).
- **[2026-10-14] Both density fields, CF4 groups only (Phase A).** Run T × CF4 groups and
  M × CF4 groups. **M × groups is Nusser's measurement with CF4 in place of CF3.** On his
  binning it should look like his Fig. 2 top panel, with b_2MRS = 1.12 and no rescaling needed.
  The two fields have different biases, so compare T and M as ζ₁/b, not raw ζ₁. Apply the
  Malmquist correction from Stage 4 to the group velocities and show the curve with and without
  it.
- **[2026-11-02] Decision for you and Adi: a depth cut for M.** Stage 3's radius histograms show the
  M pair unmatched in depth. 2MRS peaks at 40–100 h⁻¹ Mpc and has almost nothing left by 250 (median
  84), while the CF4 centers in the 2MRS mask have a second hump at 200–290 (the SDSS FP groups).
  38% of them lie beyond cz 20,000, where 2MRS has about 1,100 galaxies, so their shells hold only
  shot noise and enormous selection weights. Recommendation: **cz < 10,000 km/s as the M primary**
  (Nusser's cut, 12,077 centers), with all depths as a variant. Without a common cut, T measures
  mostly at 200–300 h⁻¹ Mpc and M mostly at 40–100, so the T-against-M comparison is like-for-like
  only on the cz < 10,000 variant.
  **[2026-12-14] Decided, superseding the recommendation:** the depth options stay open. Both
  fields first run with no cut and with the three differential shells cz 0–10,000,
  10,000–20,000 and 20,000–30,000 km/s. The 0–10,000 shell is the Nusser-like run and the
  like-for-like T-against-M comparison. M's 20,000–30,000 shell is expected to hold only shot
  noise. Which run is each field's headline is frozen on mocks ("Freeze before fitting" below).

**[2026-11-10] Amendments.**

- **Malmquist on/off is conditional.** "Show the curve with and without it" (above) applies only
  if Stage 4B decides to build a correction. Stage 6 does not wait for Stage 4B; if 4B is not
  finished, the curves are uncorrected and say so.
- **Weights.** The primary curves use the weighting scheme agreed in Stage 5 (see "What the
  no-cz-cut decision changes downstream"). The w = 1 curve is the cz < 10,000 Nusser-like variant.
  **[2026-12-14] Superseded:** w = 1 is the weight of every curve, and the ratio of sums is the
  normalization. The Nusser-like variant is the cz 0–10,000 shell.
- **The amplitude statement needs care.** "ζ₁ scales as b_T / b_2MRS" assumes one b_T. In a
  flux-limited group sample the tracers at 50 and at 250 h⁻¹ Mpc are different halos, so the
  comparison uses the pair-weighted effective bias from Stage 7. Until Stage 7 exists, the
  amplitude is written down as a ratio to theory with b left as a free number.
- **Effective redshift.** State z_eff of each weighted sample: about 0.07 at full depth, about
  0.02 for cz < 10,000. The mocks are a z = 0 snapshot, and ΛCDM fσ8 differs by a few per cent
  between the two (≈ 0.43 at z = 0 per this roadmap, 0.448 at z = 0.073 per Lai et al. 2023). The
  theory overlay uses f and σ8 at z_eff.
- **Freeze before fitting.** The cut, the weights, the binning, the fit range and the covariance
  are fixed on mocks (Stages 9–11) before any data fσ8 is looked at. Stage 6 looks at the curve's
  sign, shape and rough size only; no fσ8 is fitted from it.

**Done when:** both binnings are plotted, the sign and shape are right, and the amplitude
relative to theory has been written down. **[2026-10-14]** This holds for both T and M.
**[2026-11-10]** z_eff of each weighted sample is stated next to the amplitude.

**Prompt to start it:**

```text
Start Stage 6 of docs/real_data_roadmap.md (first measurement on real data).
Read CLAUDE.md, .claude/rules/plotting.md and that stage first, including the [2026-11-10]
amendments. Using only library functions from Stages 1-5, build
notebooks/16_first_data_dipole.ipynb: zeta^V and zeta^M with monopoles (separate figures), on
the default binning, for CF4 groups against both the Tempel (T) and 2MASS (M) density fields,
with w = 1 and the ratio-of-sums normalization (decided 2026-12-14), with no cz cut and in the
three shells cz 0-10,000 / 10,000-20,000 / 20,000-30,000 km/s. Add the with/without
Malmquist curves only if Stage 4B has built a correction. Then state the edges of Nusser's
linear 7 h^-1 Mpc binning and wait for my yes before running it. Overlay the linear-theory
dipole from dvcorr.theory (state the b, f, sigma8 and z_eff you use). Go through the roadmap's
"what right / what wrong looks like" list one item at a time and tell me which holds. No error
bars yet, and no fsigma8 fit: those choices are frozen on mocks first.
```

---

## Stage 7: Bias of the density tracer

<!-- roadmap
missions: |
  [ ] Method chosen: counts in spheres or $\xi_{TT}$ with the randoms
  [ ] Validated on masked MDPL2 against the b of notebook 09
  [ ] $b_T$ with an error bar for the primary sample and one `Ng` split
  [ ] $b_T(s)$ in depth slices that cover the CF4 centers (at least two), and the pair-weighted effective bias that matches the Stage 5 weights
  [ ] Real- or redshift-space $\sigma_{8g}$ stated, with the Kaiser factor handled
-->

**What this stage is for.** Measure how strongly Tempel groups trace the matter (b_T, or σ8g as
Nusser writes it). The dipole amplitude is proportional to b_T·fσ8, so b_T has to be known to turn
the measured amplitude into a growth rate. It also tells the mocks which halos stand in for
Tempel groups.

Nusser measured σ8g from counts in 8 h⁻¹ Mpc spheres (§5). Do the same inside the footprint with a
volume-limited cut, or measure ξ_TT with randoms (Landy–Szalay) and compare it to ξ_mm.
`pipeline/galaxy_bias.py` holds the box version. *Check:* b_T rises with an `Ng` cut. If it does
not, richness is not tracking mass.

**[2026-11-04] From Stage 4:** because of the flux limit b_T depends on s, so measure b_T(s), or at
least b_T in two depth bins. The bins must cover the CF4 centers (s = 95–263 h⁻¹ Mpc, 16–84%, median
208, *measured 11-04*), because a nearby volume-limited cut would measure a different population.

**[2026-11-10] Bias depends on depth.** In a flux-limited group sample the tracers at 50 and at
250 h⁻¹ Mpc are different halos, and an `Ng` cut is not a fixed mass cut across distance. So a
single b_T is not well defined.

- Measure b_T(s) in depth slices. A volume-limited subsample is an option only if its depth
  reaches the CF4 centers (see the 11-04 note above); a nearby one measures a different population.
- Quote the **pair-weighted effective bias** that matches the Stage 5 weights: the b that the
  weighted ζ actually sees.
- The mocks (Stage 9) abundance-match per distance. Matching n̄_T(s) with a mass threshold already
  implies a threshold that changes with s, and so a b that changes with s.
- **State whether σ8g is real-space or redshift-space.** The redshift-space monopole carries the
  Kaiser factor b² + 2bf/3 + f²/5, which contains f. So either use a projected statistic, iterate
  with f, or fit ξ_TT and ζ jointly (the README's planned joint fit). **Decision for you and
  Adi.** Recommendation: a projected statistic (w_p) for the primary b_T, because it removes f at
  the source and needs no iteration; the joint fit as a later variant.
- If richness splits are wanted, check whether the EDD Tempel table carries a group luminosity or
  mass column that is defined consistently with distance (check the column dictionary; it may not
  exist). `Ng` alone is not.

**Done when:** b_T (or σ8g) is known with an error bar for the primary sample and for one richness
split. **[2026-11-04]** It is also known in at least two depth bins. **[2026-11-10]** Also: b_T(s)
per depth slice and the pair-weighted effective bias, with the real- or redshift-space choice
stated.

**Prompt to start it:**

```text
Start Stage 7 of docs/real_data_roadmap.md (bias of the Tempel group tracer).
Read CLAUDE.md, the docstring of src/dvcorr/pipeline/galaxy_bias.py and that stage first,
including the [2026-11-04] and [2026-11-10] notes that the bias depends on depth.
Propose how to measure sigma_8g / b_T on the real (non-periodic, masked) sample: counts-in-spheres
as Nusser section 5 does, xi_TT with the Stage 4 randoms, or a projected w_p; say whether each
gives real- or redshift-space sigma_8g and how the Kaiser factor is handled; and wait for my
choice. Then implement it as library code, check it first on a masked MDPL2 sample where b is
known from notebook 09, and only then run it on Tempel. Report b_T(s) in at least two depth slices
that cover the CF4 centers, the pair-weighted effective bias for the Stage 5 weights, and b_T for
an Ng cut, and say whether the trends make sense. Check the column dictionary for a group
luminosity or mass column before proposing any richness split.
```

---

## Stage 8: Observational error bars (Nusser's bootstrap)

<!-- roadmap
missions: |
  [ ] 100 seeded bootstrap realizations of u
  [ ] Error bars on the notebook 16 figures; bootstrap covariance saved
  [ ] Bar size compared with the signal in each bin
-->

**What this stage is for.** Put error bars on the Stage 6 points that reflect only the
**measurement noise** of CF4 velocities, the way Nusser did. Perturb every u by its own error many
times and see how much the curve moves. This is one part of the total error. Cosmic variance comes
from the mocks in Stage 9.

Draw 100 realizations of u_α + N(0, σ_u,α), using the σ_u that Stage 1 settled. The error bar is
the RMS scatter of the realizations. *Expect* these bars to be **smaller** than the mock
cosmic-variance band (Nusser §6.1). If they dominate, the σ_u model is wrong or the cz cut is too
deep.

**[2026-11-10] Expect, rewritten for the full-depth sample.** The paragraph above is Nusser's
statement about a shallow (cz < 10,000) sample, and it holds for that variant only. At full depth
(median σ_u 4,430 km/s) the measurement noise may dominate the cosmic variance, and that is not by
itself a bug. The check of the σ_u model is Stage 1's std(v/σ_u) ≈ 0.91–0.98, not the ratio of the
bootstrap to the mock band. **Role of the bootstrap:** it gives the display error bars and a
cross-check of the velocity-noise part of the covariance; the mocks carry the velocity errors and
give the full covariance (Stage 10), so the bootstrap is never added on top of them.

**Done when:** Stage 6's figure carries bootstrap error bars and their covariance is saved.

**Prompt to start it:**

```text
Start Stage 8 of docs/real_data_roadmap.md (observational bootstrap error bars).
Read CLAUDE.md and that stage first, including the [2026-11-10] rewrite of the expectation, and
remind me what Stage 1 concluded about sigma_u. Implement the bootstrap as a recombination
where possible (see the "null is R realizations" contract in docs/architecture.md), seeded with
its own seed, with the Stage 5 weights. Add the error bars to the notebook 16 figures and save
the bootstrap covariance (it is a display bar and a cross-check, not a term added to the mock
covariance). Tell me how big the bars are relative to the signal per bin, separately for the
full-depth primary and the cz < 10,000 variant, and compare the latter with Nusser's statement
that velocity errors are subdominant.
```

---

## Stage 8B [2026-10-14]: CF4 individuals, source by source (Phase B)  → `notebooks/17_cf4_sources.ipynb`

<!-- roadmap
missions: |
  [ ] One CF4-individuals sample per source, each with its bootstrap, and its Malmquist correction if Stage 4B builds one
  [ ] One template amplitude $A_k$ per source with its error, paired with a density field that covers it; $\zeta_1(r)$ curves for SDSS FP, 6dF FP and TF only
  [ ] Individuals against groups, and source against source, as ratios with bands
  [ ] Every source labelled; the verdict written into the advisor notes
-->

**What this stage is for.** This is the advisor's consistency test. Phase A has a trusted
group-velocity result with error bars. Now take apart what goes into it: rerun ζ₁ on the CF4
**individual** galaxies, one distance source at a time, and check that every source tells the same
story. A source that disagrees has a zero point, a selection or an error model that cannot be
trusted. The advisor's suspect is 6dFGS.

**Do.**

- For each source k (SDSS FP, 6dFGS FP, TF, SNIa, SBF, and any others the Stage 1 addendum finds),
  run ζ₁ with its own Malmquist correction (S_k from Stage 4; **[2026-11-10]** now Stage 4B, and the correction only if 4B builds one) and its own bootstrap (Stage 8).
  Sources with too few objects at cz < 10,000 (SBF, SNII) are reported as counts, not curves.
  **[2026-11-04]** "Its own correction" means only what Stage 4's double-correction audit shows is
  still missing. For SDSS FP, use the Howlett catalog and randoms listed in Stage 4.
- **Pair each source with a density field that covers it.** SDSS FP goes with T and M. 6dFGS FP is
  southern, so it goes with **M only**. TF and SNIa (all-sky) go with M, and with T inside the
  footprint.
- Two comparisons, each shown as a ratio with its bootstrap band:
  1. **Individuals against groups:** all individuals combined against Phase A on the same density
     field. Grouping should change the noise, not the mean.
  2. **Source against source on the same density field**, and where two sources overlap on the
     sky, on the **same region**. That separates "6dF differs" from "the southern sky differs"
     (cosmic variance).
- **[2026-11-02] Two CF4 redshift questions from Stage 3**, both answerable only from the
  individuals table:
  1. *Why does CF4's `Vhel` offset from Tempel depend on the sample?* Beyond cz 15,000 it is
     −8.5 km/s for faint Tempel singletons but +1 to +4 km/s for 2MRS-bright galaxies. Compare each
     individual's cz with its SDSS (Tempel) and 2MRS redshift, by source and by brightness. That
     separates a per-galaxy redshift source from Tully-group averaging.
  2. *Is the non-dipolar CMB correction of the groups below cz 5,000 (rms 51–76 km/s) group
     averaging?* Test whether it grows with a group's angular extent or membership. If it does,
     `Vcmb` is the right group value. This matters mostly for the M arm.

**[2026-11-10] Amendments.**

- **Gate.** This stage waits for Stage 4B (velocity selection and the Malmquist decision), not for
  Stage 4. "Its own Malmquist correction" above applies only if Stage 4B builds one.
- **The primary statistic is one amplitude per source.** Fit each source's ζ₁ with the Stage 11
  template at fixed shape, giving one amplitude A_k with its error. Sources are compared through
  A_k, not curve against curve: a curve per source spreads too few objects over too many bins.
  - ζ₁(r) curves only for **SDSS FP, 6dF FP and TF**.
  - **SNIa** (945 groups, 554 at cz < 10,000) and **SBF** (235) are amplitude-only, or counts where
    even the amplitude is unconstrained.
- **Trim the combinatorics.** Two density fields × sources × Malmquist on/off × per-source mocks
  is more than this test needs. Run: each source with the density field that covers it (above),
  Malmquist on/off only if Stage 4B builds a correction, and per-source mocks only for the sources
  that get a curve.
- **The two CF4 redshift questions from Stage 3 are optional**, not part of Done when. Stage 3's
  Check 2 is to be closed on the Stage 12 radial-offset injection instead. **[2026-12-01]** Closed
  by decision; the Stage 12 injection confirms it.

**What a problematic source looks like:**

- A zero-point offset shows up first in the Stage 1 addendum's median-Vpec(cz) drift. In ζ it
  appears as a signed monopole (`per_center_u`) that grows with R, and a dipole biased in
  proportion to the drift.
- A wrong error model shows up as a source whose bootstrap scatter is far below the
  source-to-source spread.
- A Malmquist bias left uncorrected shows up as a difference that grows with cz and shrinks when
  the cz cut is lowered.

**Done when:** every source with enough objects has a ζ₁ curve with bootstrap bars, both
comparisons are plotted, and each source (6dF above all) is labelled *consistent*, *inconsistent,
explained* or *inconsistent, dropped*. That verdict is written into the advisor notes. The final
significance of any disagreement uses the per-source mocks of Stage 9. **[2026-11-10]**
Superseded in part: every source has an amplitude A_k with its error, and only SDSS FP, 6dF FP and
TF need a ζ₁ curve. The two Stage 3 redshift questions are not required.

**Prompt to start it:**

```text
Start Stage 8B of docs/real_data_roadmap.md (CF4 individuals, source by source).
Read CLAUDE.md, docs/advisor_notes.md and that stage first, including the [2026-11-10]
amendments, and remind me what the Stage 1 addendum found per source (counts, sky coverage,
median-Vpec drift) and what Stage 4B decided about a Malmquist correction. Using only library
functions, build notebooks/17_cf4_sources.ipynb: for each source, one template amplitude A_k
(the Stage 11 template at fixed shape) with its bootstrap error, each paired with a density
field that covers it (6dF with 2MASS only); zeta_1(r) curves only for SDSS FP, 6dF FP and TF;
SNIa and SBF as amplitudes or counts. Apply a Malmquist correction only if Stage 4B built one.
Plot individuals vs groups and source vs source as ratios with bands, comparing on the same sky
region where sources overlap. Tell me plainly whether 6dF agrees with the others, and how sure we
can be before the Stage 9 mocks. The two Stage 3 redshift questions are optional; ask before
spending time on them.
```

---

## Stage 9: Mock observers in MDPL2  → `src/dvcorr/mocks/` (currently empty)

<!-- roadmap
missions: |
  [ ] Mock recipe agreed: observers, tracer matching, velocity sampling, errors, and the full-depth strategy (how many effectively independent observers)
  [ ] Tracers abundance-matched to $\bar n_T(s)$ per distance; each mock builds its randoms from its own n(s) by the Stage 4 procedure
  [ ] One mock's sky map and n(s) checked against the data
  [ ] All mocks run, with M-like tracers and per-source velocity samples
  [ ] Nusser Fig. 2 top panel: data with bootstrap bars, mock mean and 1σ band
  [ ] Fig. 4 analogue through `velocity_frame_comparison`
-->

**What this stage is for.** Build fake versions of the Tempel × CF4 survey inside MDPL2, with the
same sky, the same depth, the same tracer density and bias, and the same velocity errors.
Nusser's estimator then runs on each one. The spread across mocks gives **cosmic variance plus
shot noise**, which is the main error bar. The mock mean gives the ΛCDM expectation that the data
is compared against.

- Place observers in MDPL2. With R ≈ 165 h⁻¹ Mpc (100 plus the 63-bin reach), (1000/330)³ ≈ **27
  independent spheres**, about Nusser's 30.
- In each sphere: convert to redshift space (`dvcorr.redshift_space`), apply the SDSS mask,
  subsample halos above a mass threshold to match Tempel's n̄_T(s), with the threshold chosen so
  that the mock bias matches b_T from Stage 7. Then draw CF4-like velocity objects matching CF4's
  n(s) inside the footprint (port `Imports from old repo/masks.py` `MaskMaker`), and add velocity
  errors from the Stage 1 model.
- *Checks:* mock n(s) and sky maps lie on top of the data; the mock-mean ζ matches theory at large
  r; the mock spread gives the shaded band of Nusser's Fig. 2.
- Nusser's Fig. 4 (the v–δ dipole in mocks) is the existing `velocity_frame_comparison` pipeline
  run on these mocks.
- **[2026-10-14]** Each mock also gets an **M-like** density tracer (2MASS mask and n(s), matched to
  b_M) and a **CF4-like velocity sample per source**: each source's sky, n(cz), σ_d and
  selection S_k, with the Malmquist correction applied exactly as on the data. The mock spread
  per source is what makes a Stage 8B disagreement significant or not.
- **[2026-11-04]** Howlett's 2,048 selection-matched SDSS mocks (Stage 4) are an external test of
  the SDSS FP selection and correction, alongside these mocks.

**[2026-11-10] Amendments.**

- **"27 independent spheres" holds only for the cz < 10,000 variant.** At full depth the reach is
  about 305 + 64 ≈ 370 h⁻¹ Mpc, so only a handful of independent SDSS-shaped cones fit in the
  1000 h⁻¹ Mpc box. **Decision for you and Adi: the full-depth mock strategy.** Options:
  - (a) a shallower primary cut (for example cz < 15,000), so that enough mocks fit;
  - (b) overlapping or rotated observers, with an honest count of the effectively independent ones;
  - (c) Howlett's 2,048 SDSS PV mocks (10.6 GB, not downloaded; Stage 4B has the curl line) for the
    T × SDSS-FP arm. To check first: whether they carry a full galaxy field usable as a Tempel-like
    density tracer;
  - (d) a larger simulation.

  Recommendation: decide together with the weights (Stage 5), since inverse-variance weights lower
  the effective depth. **[2026-12-14]** The weights are now w = 1, which keeps the full depth
  (notebook 18: weighted median R ≈ 208 h⁻¹ Mpc), so this decision cannot be avoided. It is the
  first question in `docs/draft_message_adi_decisions_2.md`. Howlett's mocks are in fact downloaded
  (`data/external/howlett2022_sdss_pv_mocks/mocks.tar.gz`, 10.6 GB, not yet unpacked). Check (c) first, because it costs only a download and would settle the T ×
  SDSS-FP arm; fall back on (b) with the independent count measured from the scatter across
  observers.
- **Abundance matching is per distance.** Matching n̄_T(s) with a mass threshold already implies a
  threshold, and so a bias, that changes with s (Stage 7).
- **Randoms per mock.** Each mock builds its randoms from its own n(s) with the Stage 4 function,
  so the radial-integral-constraint suppression is in the templates and the covariance.
- **The mocks carry the velocity errors** and give the full covariance, signal × noise cross terms
  included (Stage 10). The bootstrap is not added on top.
- **Malmquist in the mocks** follows Stage 4B: the per-source selection is always applied; a
  correction is applied only if Stage 4B builds one.

**Done when:** you have Nusser's Fig. 2 top panel: data points with bootstrap bars, mock mean in
redshift and real space, and the mock 1σ band.

**Prompt to start it:**

```text
Start Stage 9 of docs/real_data_roadmap.md (MDPL2 mock observers).
Read CLAUDE.md, docs/architecture.md and that stage first, including the [2026-11-10]
amendments, plus the docstrings of src/dvcorr/redshift_space.py and
"Imports from old repo/masks.py". First propose the mock recipe with the numbers you would use:
observer placement, and for the full-depth sample how many effectively independent observers
fit (options a-d in the stage); how tracers are abundance-matched to nbar_T(s) per distance and
to b_T; CF4-like velocity sampling; velocity errors, which the mocks carry. Wait for my OK.
Implement in src/dvcorr/mocks/ with its own seeds. Each mock builds its randoms with the Stage 4
function on its own n(s). Before running all mocks, show me one mock's sky map and n(s) against
the data. Ask before any long run. Final product: Nusser Fig. 2 top panel (data + bootstrap
bars, mock mean in z- and real space, mock 1-sigma band), and the Fig. 4 analogue via
velocity_frame_comparison.
```

---

## Stage 10: Significance (Nusser eq. 34)

<!-- roadmap
missions: |
  [ ] Covariance from the mocks carrying the velocity errors (one accounting), Hartlap factor stated; bootstrap as a cross-check
  [ ] χ² against zero and against the mock mean for $\zeta^V$ and $\zeta^M$, in σ
  [ ] Jackknife over sky patches as a secondary, internal error check
-->

**What this stage is for.** Answer two yes/no questions with numbers. Is the measured dipole
**different from zero**? Is it **consistent with ΛCDM**? Both are a χ² with the full covariance
(mocks plus bootstrap).

Total covariance = mock covariance + bootstrap covariance. Compute χ² against zero (Nusser: 38.7
and 34.9 for 9 points, 4.35σ and 4σ) and χ² against the mock mean. Covariance from 27 mocks with 9
bins is noisy, so apply the Hartlap correction and state it.

**[2026-11-10] One accounting of the velocity noise.** This supersedes "total covariance = mock
covariance + bootstrap covariance". Stage 9 already puts the velocity errors into the mocks, so
adding the bootstrap covariance on top counts the velocity noise twice.

- **The covariance is the mock covariance, with the errors in the mocks.** That also captures the
  signal × noise cross terms. The bootstrap gives the display bars and a cross-check: (mock
  covariance with errors) − (mock covariance without errors) ≈ bootstrap covariance.
- **Hartlap factor (N − p − 2)/(N − 1), stated.** With 27 mocks it is 0.62 for 9 bins and 0.38 for
  the 15 default shells. With fewer independent mocks at full depth (Stage 9) it gets worse, which
  is one more reason to keep the data vector short.
- **The fitted data vector is r > 15 h⁻¹ Mpc.** On the default ladder that is 4 shells: [16, 22.6),
  [22.6, 32), [32, 45.3), [45.3, 64]. On Nusser's linear binning it is 7.
- **Shells below about 3 h⁻¹ Mpc are plotted (rule 10) but stay out of every covariance and fit.**
  A group's redshift-space position is smeared by ~3 h⁻¹ Mpc along the line of sight per 300 km/s.
  On the default ladder the χ² against zero therefore starts at the [2.83, 4) shell, which leaves 9
  shells. On Nusser's binning his 9 points are kept for the direct comparison with his numbers,
  noting that his first bin [0, 7) includes the smeared scales.
- **Jackknife over sky patches** as a secondary, internal error check (the README promises it). It
  carries the data's own cosmic variance and noise, and must agree with the mock errors in order of
  magnitude; a large disagreement points at the mocks.

**Done when:** both χ² values and their significances are reported for ζ^V and ζ^M.
**[2026-11-10]** With the covariance from the mocks only, the Hartlap factor stated, and the
jackknife errors shown next to the mock errors.

**Prompt to start it:**

```text
Start Stage 10 of docs/real_data_roadmap.md (significance, Nusser eq. 34).
Read CLAUDE.md and that stage first, including the [2026-11-10] note on one accounting of the
velocity noise. Build the covariance from the mocks that carry the velocity errors (do not add
the bootstrap covariance on top), apply the Hartlap correction and state its factor, and check
that (mock covariance with errors) - (without errors) is close to the bootstrap covariance.
Leave every shell below about 3 h^-1 Mpc out of the covariance. Compute chi^2 against zero and
against the mock mean for zeta^V and zeta^M, on Nusser's binning and on the default ladder, and
convert both to sigma. Show the correlation matrix. Add a jackknife over sky patches as an
internal check. Put the numbers next to Nusser's (38.7 / 34.9; 14.97 / 11.13) and explain what
any difference means.
```

---

## Stage 11: Growth rate (Nusser eqs. 35–36, Fig. 3)

<!-- roadmap
missions: |
  [ ] The fit recovers fσ8 ≈ 0.43 on the mocks
  [ ] Cut, weights, binning, fit range and covariance frozen on mocks before the data fit is looked at
  [ ] fσ8 and β with 1σ errors from the data (the Fig. 3 analogue)
  [ ] fσ8($z_{\rm eff}$) quoted and set against the prior-work values
-->

**What this stage is for.** Turn the dipole amplitude into a cosmological number, fσ8 (and
β = f/b). Fit the measured curve with templates from the mocks, which scale as fσ8·σ8g plus a
small (fσ8)² term. The fit uses only the large-scale points, where linear theory holds. First,
test that the fit recovers the known answer on the mocks themselves.

Model: ζ = fσ8·σ8g·ξ¹_uδ + (fσ8)²·ξ¹_uw, with templates from the mocks. Minimize
−2lnP = χ² + ln det C(fσ8), using only r > 15. Then β = fσ8/σ8g. *Sanity:* MDPL2's own fσ8 ≈ 0.43,
Planck ≈ 0.43, and Nusser found 0.40 ± 0.08 (ζ^V). **[2026-11-10]** Also the values on the same
velocities in "Prior work on the same data, and what is new here": 0.33–0.41 from the SDSS PV
analyses at z_eff = 0.073, and 0.45 ± 0.055 from DESI DR1 at z = 0.07. Expect a consistency
measurement, not a tighter one.

**[2026-11-10] Amendments.**

- **Fixed covariance as primary.** This supersedes the ln det C(fσ8) form above as the primary
  fit: use a covariance fixed at the fiducial model, and minimize χ² alone. The ln det C(fσ8) form
  is a variant only if the number of mocks is much larger than the number of bins, because with few
  mocks the fσ8-dependence of C is noise.
- **Fitted vector:** r > 15 h⁻¹ Mpc, 4 shells on the default ladder and 7 on Nusser's binning
  (Stage 10).
- **Freeze before fitting.** The cut, weights, binning, fit range and covariance are fixed on the
  mocks before the data fit is looked at. The mock-recovery test is run with exactly the frozen
  choices.
- **Effective redshift.** Quote fσ8(z_eff) of the weighted sample: about 0.07 at full depth, about
  0.02 for cz < 10,000. The mocks are a z = 0 snapshot, and ΛCDM fσ8 differs by a few per cent
  between the two (≈ 0.43 at z = 0 per this roadmap, 0.448 at z = 0.073 per Lai et al. 2023), so
  the mock-recovery target and the data comparison are each stated at their own redshift.

**Done when:** the fit recovers fσ8 ≈ 0.43 on the mocks, and the data curve gives fσ8 and β with
1σ errors. That is Nusser's Fig. 3. **[2026-11-10]** The choices were frozen before the data fit,
and the data value is quoted as fσ8(z_eff) next to Nusser's and the prior-work values.

**Prompt to start it:**

```text
Start Stage 11 of docs/real_data_roadmap.md (growth rate, Nusser eqs. 35-36 and Fig. 3).
Read CLAUDE.md, the relevant pages of literature/1703.05324v2 (grep the .txt for "(35)"),
and that stage first, including the [2026-11-10] amendments and the section "Prior work on
the same data, and what is new here". Implement the fit with a covariance fixed at the
fiducial model (the fsigma8-dependent ln det C form only as a variant, and only if there are
many more mocks than bins), r > 15 only. Write down the frozen choices (cut, weights,
binning, fit range, covariance) before any data fit. First run it on each mock and show me
the distribution of recovered fsigma8 (it must centre on MDPL2's value at z = 0); only then
fit the data. Produce the Fig. 3 analogue and beta = fsigma8/sigma8g with the Stage 7
effective sigma8g. Quote fsigma8(z_eff) and put it next to Nusser's 0.40 +- 0.08 and the
prior-work values (after checking each against its PDF).
```

---

## Stage 12: Robustness and null suite (methodological note §6.2)

<!-- roadmap
missions: |
  [ ] Every variant in the list run through the same pipeline
  [ ] Summary table and ratio-to-primary figure with both bands
  [ ] Every variant judged against the mock scatter of (variant − primary); every outlier explained
-->

**What this stage is for.** Try to break the result. Change every choice that could reasonably
have been made differently, and check that the answer moves no more than the error bars allow.
Then run the tests that must come out as zero. A result that survives this is a result.

Velocity shuffle; duplicate test; **overlap test** (remove the 25,439 identity matches, where the
velocity object sits inside its own density field at y ≈ 0); velocity definition (`Vpwf`, and
`Vpds`, which should degrade badly at large cz); center choice; richness cuts; czmax of 8k, 10k
and 15k; CMB against LG frame; and a north/south split. Report each one as a ratio against the
primary, with the bootstrap band.

**[2026-10-14]** Also: T against M as the density field; groups against individuals; each CF4
source (Stage 8B, now with the mock bands); and the Malmquist correction on against off.

**[2026-11-02] CF4 redshift-offset injection (from Stage 3).** CF4's u is built from its own
`Vcmb`, and with the ln ramp ∂u/∂cz ≈ 1, so a cz offset of δ becomes a u offset of about δ. Per
object that is nothing (σ_u ≈ 4,430 km/s at depth). But it is coherent over about 9,000 deep
centers, and a constant δu enters the group-centered dipole as about 3δu⟨µ⟩, with ⟨µ⟩ largest at
the z = 0.1 edge. Shift u by the CF4 − Tempel offset **of the T velocity sample itself**, not by a
CF4-wide average, since the offset depends on the sample. That is close to the singleton curve
(notebook 14 §5): −2.5 km/s at cz 11,000 to −14 km/s at 28,500. Report the shift in ζ₁ and ξ_Tu,1
as a ratio against the primary. If it is well inside the band, close the Check 2 mission of
Stage 3. **[2026-12-01]** Check 2 is already closed by decision; this injection confirms it, and a
shift outside the band reopens it.

**[2026-11-10] Amendments.**

- **One general radial-offset injection.** The CF4 redshift-offset injection above is folded into
  a single δu(cz) injection, run at two sizes:
  1. the CF4 − Tempel offset of the T velocity sample (above), which confirms the closure of
     Stage 3's Check 2 (closed by decision 2026-12-01);
  2. a **per-source zero-point shift** of ± a few hundredths of a mag (the value goes in config,
     rule 4). Stage 1's own limits allow 0.01–0.03 mag per source, and
     (ln10/5)·0.02 mag·25,000 km/s ≈ 230 km/s of coherent radial velocity, far more than the
     14 km/s redshift offset.
- **More variants:** the n(s) smoothing scale of the randoms (Stage 4); the weighting scheme (the
  w = 1, cz < 10,000 Nusser-like variant against the primary weights); Malmquist on against off
  only if Stage 4B built a correction.
- **How a variant is judged.** With about 15 variants, several will move by more than 1σ by chance.
  Judge each variant by the scatter of the *difference* (variant − primary) across the mocks, not by
  the primary's error bar. Variants that share most of the data with the primary have a much
  smaller difference scatter than the primary's error, so a "small" shift can still be
  significant, and the reverse.

**Done when:** a table of all variants exists, with each one either consistent with the primary
or explained. **[2026-11-10]** "Consistent" is measured against the mock scatter of the
difference.

**Prompt to start it:**

```text
Start Stage 12 of docs/real_data_roadmap.md (robustness and null suite).
Read CLAUDE.md, the docstring of src/dvcorr/pipeline/robustness.py and that stage first,
including the [2026-11-10] amendments. Run each variant in the roadmap's list through the same
library pipeline (no forks), each with its own seed where random, on the data and on every
mock. Include the general radial-offset injection (the T sample's CF4 - Tempel offset, and a
per-source zero-point shift with its size in config). Produce one summary table and one
ratio-to-primary figure with the bootstrap and mock bands, and judge each variant by the mock
scatter of (variant - primary), not by the primary's error bar. For every variant outside that
scatter, propose a physical explanation before I accept it. Ask me before the LG-frame run,
because it touches the conventions.
```

---

## Stage 13 (stretch): Nusser §7, Wiener-filter reconstruction

<!-- roadmap
missions: |
  [ ] Decided with Adi whether it is part of the full reproduction
  [ ] Plan written: the matrices, the error model, the grid
-->

**What this stage is for.** Nusser's second half: reconstruct the full 3D velocity field from
the radial velocities with a Wiener filter, and repeat the dipole with 3D velocities (Fig. 2
bottom, Figs. 5–7). This is a project in its own right. Decide with Adi whether it is part of
"full reproduction."

**[2026-11-10]** Out of scope unless Adi asks for it. Nothing in Stages 1–12 depends on it.

**Prompt to start it:**

```text
Start Stage 13 of docs/real_data_roadmap.md (Wiener-filter reconstruction, Nusser section 7).
Read CLAUDE.md and pages 7-9 of literature/1703.05324v2 (grep the .txt first). Plan only: lay
out what a Wiener-filter v reconstruction needs here (the data-data and data-signal matrices from
the Gorski functions in dvcorr.theory, the CF4 error matrix, the grid) and what it would take,
and wait for my decision before writing code.
```

---

## Nusser figure → our product

| Nusser | Ours | Status |
| --- | --- | --- |
| Fig. 1 theory | `intuition/nusser_dipole_real_and_redshift_space.ipynb` | done |
| Fig. 2 top (data + mocks) | Stages 6, 8, 9 (M × CF4 groups is the like-for-like version) | to do |
| — (advisor, 2026-10-14) CF4 source consistency | Stage 8B (**[2026-11-10]** after Stage 4B) | to do |
| χ² null / ΛCDM | Stage 10 | to do |
| Fig. 3 fσ8, β | Stage 11 | to do |
| Fig. 4 v–δ in mocks | `velocity_frame_comparison` on Stage 9 mocks | machinery done |
| Fig. 2 bottom, 5–7 (WF) | Stage 13 | stretch |

## Files touched over the full roadmap (as each stage is started)

- New: `src/dvcorr/pipeline/real_catalogs.py` (loaders, unique groups, positions);
  `src/dvcorr/selection/` (footprint, n(s), randoms); the masked-sky normalization next to
  `estimators/shell_dipole.py`; `src/dvcorr/mocks/` (observers, mock selection); and the notebooks
  numbered 11 onward.
- **[2026-10-14]** New data: a 2MASS catalog and the CF4 individual-galaxy table (EDD), with
  loaders in `real_catalogs.py`. The selection functions S_k and the Malmquist correction go in
  `src/dvcorr/selection/`, and per-source mock selection goes in `src/dvcorr/mocks/`.
- Config: `config/cosmology.py` gains `H0_CF4`; `config/paths.py` gets the Tempel filename fix
  **[2026-10-14]** and the 2MASS and CF4-individual paths. **[2026-11-04]** It also gets the VAGC
  mangle mask, the VAGC window file, and the Howlett catalog, randoms and mocks.
- Docs: a one-line entry in `docs/architecture.md` per new file. The "n̄ is the box mean"
  contract gains its sky counterpart (n̄V_b → α_R × random count).
- **[2026-11-10]** New notebooks are numbered 15 (Stage 5), 16 (Stage 6) and 17 (Stage 8B), since
  13 and 14 are taken. Stage 4B's S_k (and a Malmquist correction, if one is built) go in
  `src/dvcorr/selection/`. Config gains the per-center weight parameters (Stage 5), the n(s)
  smoothing scale (Stage 4) and the zero-point shift size (Stage 12). The PDFs of the prior-work
  papers go in `literature/` with `.txt` twins.

## Verification (per stage)

- Each stage's **Done when** line is its acceptance test.
- `pytest` passes, including the sky sign gates and the bridge test from Stage 5, before any data
  ζ is plotted.
- Stage 11's mock-recovery test (fσ8 ≈ 0.43 on mocks) passes before the data fit is quoted.
- **[2026-11-04]** The double-correction audit (Stage 4) is written down before any S_k is designed.
- **[2026-10-14]** The MDPL2 Malmquist test (Stage 4) passes before any corrected real velocity is
  plotted. **[2026-11-10]** It is Stage 4B's now, and it first decides whether a correction is built
  at all.
- **[2026-11-10]** The cut, weights, binning, fit range and covariance are frozen on mocks, and
  written down, before the data fσ8 is looked at.
- **[2026-11-10]** The covariance counts the velocity noise once (mocks with errors); the bootstrap
  is a cross-check.
- **[2026-11-10]** Every prior-work number is checked against its PDF before it is quoted.
- Every edited notebook is re-executed headlessly (rule 11).
