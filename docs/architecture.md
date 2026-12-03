# Architecture — index

This file is an **index**, not a description. Every module below carries its own
module-level docstring (and, for estimators/pipeline modules, exhaustive function/class
docstrings) that is the definition site for what it does, its shapes, arguments, and
behavior — read the file, not this page, for that detail.

**Governing rule (CLAUDE.md hard rule 8):** touched only when a file is added, removed,
or changes responsibility. Never updated to restate something a docstring already says.
If this index and the code disagree, the code is right and this file has a bug.

**Status tags:** **[done]** implemented and tested · **[stub]** signature/docstring only ·
**[empty]** directory reserved, no code yet.

The project is an editable-installed package, `dvcorr`, laid out under `src/` (setuptools
src layout, `pyproject.toml`). `import dvcorr…` works identically in scripts, notebooks,
and tests — no `sys.path` bootstrap, no run-from-root requirement.

---

## Module index

`pyproject.toml` — packaging: declares `dvcorr` (`src` layout), runtime deps, the `dev`
extra (`pytest`), and `testpaths = ["tests"]`. `requirements.txt` is `-e .[dev]`.

### `src/dvcorr/`

- `__init__.py` **[done]** — package root; `__version__` only, no submodule imports.
- `conventions.py` **[done]** — frozen conventions: pair orientation, µ, the observer,
  reference frame, sign, catalog columns (hard rule 1).
- `geometry.py` **[done]** — pure geometry primitives (`unit_vector`, `pair_separation`,
  `radial_flow_axis`, `mu_cosine`); the layer the sign convention lives in.
- `redshift_space.py` **[done]** — the redshift-space coordinate transform: displace a
  halo along its own line of sight by its own radial velocity.

### `src/dvcorr/config/` — tunable settings (counterpart to `conventions`'s frozen ones)

- `paths.py` **[done]** — `PathsConfig`: catalog/output locations, repo-root-relative;
  `halo_catalog(name)` resolves a catalog name to its CSV or Parquet path. `dm_snapshot`
  is named by its own field, not through `halo_catalog` — it is a particle snapshot of a
  different box, not one of `VALID_CATALOGS`.
- `cosmology.py` **[done]** — `CosmologyConfig`: MDPL2 cosmology metadata; self-checks
  against `conventions.HUBBLE_PARAM`; plus the observed catalogs' metadata (`H0_CF4`,
  `H0_TEMPEL`, `Om0_TEMPEL`). Also the derived-background free functions
  (`matter_density_parameter`, `growth_rate`, `hubble_h_units`, `scale_factor_hubble`) —
  the single definition of `f(z)` and of the `a H` that converts h⁻¹ Mpc to km/s — and
  `comoving_distance_h_units`, the one χ(z) of the data arm.
- `shells.py` **[done]** — `ShellConfig` + free builders (`linear_shell_edges`,
  `log_shell_edges`, `volume_weighted_shell_radii`): radial shell binning.
- `selection.py` **[done]** — `SelectionConfig`: placeholder knobs for `mocks/`/`selection/`.
- `catalog.py` **[done]** — `CatalogConfig`: which halo catalog a run reads (`CATALOG_FULL`,
  `CATALOG_MVIR12`) and which halos it keeps from it (mass bounds, subhalos).
- `samples.py` **[done]** — `SampleConfig`: the Stage 2 cuts that build the real-data analysis
  samples (CF4 cz cut, Tempel richness, footprint nside, which CF4 velocity is u), and the
  velocity-definition names (`VALID_VELOCITY_DEFINITIONS`).
- `settings.py` **[done]** — `Settings` aggregator + `default_settings()` factory.
- `__init__.py` **[done]** — re-export surface over the above.

### `src/dvcorr/estimators/`

- `__init__.py` **[done]** — package docstring only.
- `shell_dipole.py` **[done]** — the group-centered estimator `shell_dipole` (ξ_Tu, the
  simulation-validation cross-check) **and** the velocity-centered estimator
  `velocity_centered_shell_dipole` (ζ, Nusser 2017 eq. 23–24, the production target),
  plus shared helpers (`real_y10`, `core_center_mask`, `expected_shell_occupancy`,
  `center_standard_error`, `per_center_shell_counts`).
- `velocity_frame_dipole.py` **[done]** — `velocity_frame_shell_dipole`: an observer-free
  variant of the velocity-centered estimator (axis = full 3-D flow direction instead of
  its radial projection). Reuses `core_center_mask`/`real_y10` from `shell_dipole.py`.

### `src/dvcorr/theory/` — linear-theory predictions, velocity-centered (Nusser 2017)

The analytic arm: `P_lin(k)` in, predicted multipole out; no catalog, no observer, no
estimator. Speaks Nusser's separation `y` (velocity → density) throughout, so its
multipoles relate to the pipeline's by `conventions.nusser_multipole_sign`.

- `__init__.py` **[done]** — package docstring: the orientation and normalization
  conventions that govern the whole subpackage. No submodule imports.
- `transforms.py` **[done]** — the spherical-Bessel k-integrals everything is built from:
  `bessel_moment` (arbitrary `ell` and power of `k`), the FFTLog bias selector
  `fftlog_tilt`, the master integrals `a_integral`/`b_integral`/`psi_perp_integral`, the
  brute-quadrature reference `bessel_moment_quadrature`, and `log_interp`.
- `gorski.py` **[done]** — the Górski (1988) functions `psi_perp`, `psi_parallel`,
  `psi_minus` and the derivatives `psi_perp_prime`, `psi_minus_prime`; the
  `GorskiFunctions` holder and its `gorski_identity_residual`.
- `dipole.py` **[done]** — the public first moment `xi_udelta_dipole`, the un-cancelled
  `dipole_from_gorski` it is checked against, the scalar `dipole_amplitude` /
  `kaiser_dipole_bias` / `dipole_boost`, and the space/convention constants.
- `wide_angle.py` **[done]** — exact finite-distance geometry (`wide_angle_geometry`),
  `xi_uu`, the numerical `legendre_moment`, and the two moment functions behind Nusser's
  Fig. 1 curves 3–5.

### `src/dvcorr/pipeline/` — reusable stage functions, consumed by `scripts/` and `notebooks/`

- `__init__.py` **[done]** — package docstring only; no re-exports, each module is
  imported by name.
- `catalog_conversion.py` **[done]** — one-time CSV → Parquet conversion of the halo
  catalogs, streamed and cache-and-skip; both catalogs get one shared schema.
- `mass_diagnostics.py` **[done]** — the mass funnel: log₁₀(m_vir) distribution of the
  halos surviving each selection stage, as a printed table and a two-panel figure.
- `shell_plotting.py` **[done]** — the one drawing primitive for per-shell curves,
  `draw_shell_series` + `finish_shell_axis`, in both renderings: the line through r_eff and
  its binned lookup companion (hard rule 10). Every figure builder's `binned` flag routes
  through it.
- `velocity_centered.py` **[done]** — the shared base: load/carve, candidate drawing,
  shared-center selection (`SharedCenterSet`/`select_shared_centers`), running
  `velocity_centered_shell_dipole`, normalization (`NormalizedDipole`,
  `normalize_stacked_dipole`, `normalize_result`, the velocity-shuffle null), and
  the two-panel figure. Both comparison pipelines
  below build on this module rather than duplicating it.
- `velocity_frame_comparison.py` **[done]** — observer-frame ζ₁ vs. the observer-free
  velocity-frame dipole, on an identical shared center set; the random-axis null
  (`random_axis_null_dipoles`) and the two comparison figures.
- `redshift_space_comparison.py` **[done]** — the unchanged `velocity_centered_shell_dipole`
  run twice (real vs. redshift-space positions, `dvcorr.redshift_space`), on a shared
  center set built with a widened real-position margin; the buffered tracer carve,
  membership diagnostics, and the two comparison figures.
- `dm_snapshot.py` **[done]** — the Gadget-4 dark-matter particle snapshot
  (`data/DM_simulation.hdf5`, a 300 h⁻¹ Mpc constrained box, NOT MDPL2) as a tracer field
  the two comparison pipelines above consume unchanged: `SnapshotBox` +
  `read_snapshot_header` (box, cosmology and resolution read from the file, units checked),
  `snapshot_observer` / `snapshot_number_density` / `check_run_geometry` (this box's
  counterparts to the MDPL2-frozen `OBSERVER_POSITION`, `box_number_density` and
  `MAX_ANALYSIS_RADIUS`), and the two replacement loaders `load_and_carve_particles` /
  `load_and_carve_particles_buffered`. Loaders only — it defines no estimator and forks
  no pipeline stage.
- `robustness.py` **[done]** — the five "is this shell real, or one noisy draw?" tests for
  the velocity-centered dipole: `PerCenterStack` + `restack` (the one home for rebuilding a
  normalized curve from a centre subset, `normalize_stacked_dipole`-exact) and `merge_shells`
  (the fine-to-coarse bridge, so a resolved ladder can be compared to a wide-binned run), then
  `precision_ladder`, `bootstrap_confidence`, `trim_ladder`, `seed_repeats` and
  `property_split` (with its `crowding_split` / `speed_split` wrappers) and the six-panel
  `make_robustness_figure`. Frame-agnostic via the `PerCenterResult` protocol; only
  `seed_repeats` costs an estimator pass.
- `frame_ratios.py` **[done]** — shell-by-shell ratios between the three frames the same
  box is measured in (velocity, observer, redshift space): `FrameCurve` + `frame_curve`
  (a pipeline-agnostic view of any `NormalizedDipole`), `frame_ratio` / `frame_ratios`
  with the zero-crossing pole guard and the sign-branch split, `format_frame_ratio_table`
  and the two-panel `make_frame_ratio_figure`. Imports no other comparison pipeline —
  it consumes their normalized output.
- `galaxy_bias.py` **[done]** — the large-scale linear bias `b` of the ζ₁ tracer samples:
  real-space `xi_hh` / `xi_hm` / `xi_mm` (Corrfunc, periodic natural estimator), the three
  bias estimates and their constant fit, the Tinker (2010) mass-function cross-check
  (including the host-mass resolution subhalos need), the CAMB/mcfit theory curves, the
  ζ₁ amplitude-ratio test between the two catalogs, the estimator-free
  `measure_velocity_density_correlation` that the ζ₁ normalization is audited against, and
  the figures. Does not import the other pipeline modules.
- `halo_class_comparison.py` **[done]** — both comparisons above re-run with the centers
  restricted by halo class (subhalo vs. parent): the class definitions
  (`center_class_mask`), the per-class orchestration, the two class-contrast figures, and
  the sub-h⁻¹-Mpc occupancy histogram (`class_shell_occupancy`).
  Requires `catalog_conversion`'s `num_of_subhalos` column, so it runs on `full` only.
- `real_catalogs.py` **[done]** — the observed catalogs (CF4 groups and velocities, the
  Tempel galaxy table, the 2MRS K ≤ 11.75 galaxies) read as EDD publishes them: the
  five-line-header reader (`read_edd_csv`) with its column dictionary, the four loaders, sky
  geometry (including the 2MRS latitude mask), and the
  reverse-engineered formulas behind CF4's `fV`/`Vpds`/`Vpwf`/`Vpec` and the eDM → σ_u error;
  and Stage 2, the analysis samples: Tempel collapsed to one row per group/singleton and the
  2MRS galaxies as the two density fields, the CF4 velocity sample for each (optional cz cut,
  SDSS occupied-pixel footprint or 2MRS mask, ln-restored u), the duplicate tests and the
  {T, M} counts matrix. Stage 3's positions are in `sky_positions.py`.
- `real_catalog_audit.py` **[done]** — Stage 1 audit of those tables: units against ranges,
  the two CF4 files against each other, the Tempel traps, footprint area, the rounding-judged
  column reconstruction, the σ_u tests, and (Stage 1 addendum) the 2MRS checks and
  cross-match, the three-catalog sky overlap, and CF4 by distance method with its
  zero-point drift test, the four-velocity test (published `Vpwf`/`Vpec`, or `Vpds`, against
  the ln and log₁₀ rebuilds); plus the audit figures. Only notebooks 11, 12 and 13, and
  `vpwf_error_figures.py`, import it.
- `sky_positions.py` **[done]** — Stage 3: the three catalogs in one redshift-space system
  (CMB frame, h⁻¹ Mpc, one χ(z), observer at the origin): s_T from `dc` × Tempel's h, s_V =
  χ(`Vcmb`/c), s_M via Tempel's additive CMB correction; the CMB-apex dipole fits.
- `coordinate_checks.py` **[done]** — Stage 3's Checks 0–3 on those positions (apex fits,
  `dc` rebuilt, pgc-match residual trends) and their figures. Only notebook 14 imports it.
- `estimator_choices.py` **[done]** — MDPL2 tests of the three choices put to Adi before
  Stage 5 (center weights, per-center vs ratio-of-sums normalization, depth cuts):
  CF4-like centers per sky region with 20% distance noise, one cached estimator pass per
  observer (plus selected-sky data and random passes), every option scored as a
  recombination (`weighted_stack`, `masked_stack`) by its fitted-amplitude error and bias,
  and the figures. Only notebook 18 imports it.
- `vpwf_error_figures.py` **[done]** — notebook 13's figures of the `Vpwf` log₁₀ error, drawn
  from `real_catalog_audit`'s tables in a publication style (Okabe–Ito, lettered panels)
  that deliberately departs from the project's audit figures; computes nothing.

### `src/dvcorr/selection/` **[empty]**

Reserved for CF4-like angular/radial masks, the selection function φ(r), random catalogs.
Port target: the old repo's `masks.py`.

### `src/dvcorr/mocks/` — MDPL2 mock observers (Stage 9 grows here)

- `observers.py` **[done]** — mock-survey geometry in a periodic box: `observer_lattice`,
  `periodic_carve` (minimum image about any observer), equal-area sky regions of whole
  HEALPix pixels, checked edge-connected (`SkyRegions`, `sky_region_index`), radially
  matched draws, radial thinning and its randoms, the expected-count quadrature
  (`selected_shell_volume` / `selected_volume`), and `shell_completeness`. Still to come: halo selection matched to
  n̄_T(s), mock covariance (old repo's `overdensity.py`, `data_loader.py`).

### `scripts/` — thin, headless, reproducible drivers (`python -m scripts.<name>`)

- `plot_velocity_centered_dipole.py` **[done]** — drives `pipeline.velocity_centered`, saves one PNG.
- `plot_velocity_frame_comparison.py` **[done]** — drives `pipeline.velocity_frame_comparison`, saves two PNGs.
- `plot_redshift_space_comparison.py` **[done]** — drives `pipeline.redshift_space_comparison`, saves two PNGs.
- `plot_halo_class_comparison.py` **[done]** — drives `pipeline.halo_class_comparison`; one
  catalog load, four runs (two comparisons × two center classes), saves seven PNGs.
- `convert_mdpl2_catalog.py` **[done]** — drives `pipeline.catalog_conversion`; run once per
  catalog before any pipeline run.

Each sets `matplotlib.use("Agg")` at import time, before importing its pipeline module;
none contain algorithmic content (see Cross-cutting contracts below).

### `tests/`

- `test_geometry.py` **[done]** — the sign gate (infall → negative dipole); the
  load-bearing test the project hangs on.
- `test_shell_dipole.py` **[done]** — estimator-level sign gate, nulls, binning, edge cases
  for `shell_dipole`.
- `test_velocity_centered_dipole.py` **[done]** — joint sign gate (ξ_Tu vs. ζ), flow-signed
  axis, shuffle null, log-binning invariance gate, redshift-space sign gate.
- `test_redshift_space.py` **[done]** — transform-level tests for `dvcorr.redshift_space`.
- `test_redshift_space_comparison.py` **[done]** — pipeline-level tests for
  `redshift_space_comparison` (shared-center alignment, membership diagnostics).
- `test_velocity_frame_dipole.py` **[done]** — sign gate and frame-agreement limit for the
  observer-free dipole; random-axis null.
- `test_theory.py` **[done]** — `dvcorr.theory`: closed-form and quadrature checks per
  `(ell, k_power)`, the Górski identity, the exact `j₂` cancellation with its
  printed-sign negative control, the parameter scalings and collapse, `aH = 100`, and the
  wide-angle DOL limits and `r_obs⁻²` convergence.
- `test_settings.py` **[done]** — `dvcorr.config` dataclass tests.
- `test_catalog_conversion.py` **[done]** — conversion schema, row order, cache-and-skip,
  on tiny synthetic CSVs.
- `test_catalog_equivalence.py` **[done]** — the superset relation between the two
  catalogs, against the real files; skipped when they are absent.
- `test_halo_class_comparison.py` **[done]** — class disjointness, the unknown-count
  sentinel guard, and both class-contrast figures, on synthetic arrays.
- `test_mass_diagnostics.py` **[done]** — mass-funnel construction guards and figure build.
- `test_real_catalogs.py` **[done]** — the EDD reader on tiny synthetic EDD CSVs, the CF4
  velocity formulas and their limits, the audit checks on planted defects, the Stage 2 sample
  builders for T and M (singletons, Rg fallback, duplicate tests, the 2MRS mask, no velocity
  filled), and (skipped when
  `data/` lacks them) the Stage 1 and Stage 2 counts on the real files.
- `test_sky_positions.py` **[done]** — χ(z) against quadrature and closed forms, Tempel's h
  and Ωm, the apex fit and the additive/exact forms, the three position builders (h, `fV`/`D`
  ignored, z ≤ 0 flagged, CMB-frame guard), the `dc` rebuild; and (skipped without `data/`)
  the Stage 3 numbers on the real files.
- `test_estimator_choices.py` **[done]** — the recombination equals `normalize_stacked_dipole`
  at w = 1 and true u, noise averages away, the infall sign gate under noise, weights and both
  selected-sky normalizations, their uniform-limit reduction, and the mock geometry
  (periodic carve across a face, equal-area regions, matched draws, thinning against randoms).
- `test_robustness.py` **[done]** — `dvcorr.pipeline.robustness`: the `restack` ==
  `normalize_stacked_dipole` contract, the subset-size divisor, ladder unbiasedness, the
  bootstrap/SEM agreement in the well-behaved regime, symmetric (|·|) trimming, an injected
  mechanism the split must recover, seed-stream distinctness, and the figure's axis scales.
- `test_frame_ratios.py` **[done]** — `dvcorr.pipeline.frame_ratios`: the chain identity
  `(3D/obs)·(obs/z) = 3D/z`, the shell-edge-mismatch refusal, the pole guard and its
  unguarded counterpart, the sign-branch split, and the figure's linear axes, legend means
  and broken-at-a-pole connecting line.
- `test_plot_wiring.py` **[done]** — pins the log/linear axis-scale wiring, the
  `DipoleFigures` dipole/monopole split (hard rule 6), and the line-through-r_eff
  rendering and starts-at-r=0 axis contract (hard rule 10).
- `test_shell_plotting.py` **[done]** — the binned view: one flat segment per shell over
  its own edges at the line view's value, r_eff marked, NaN as a gap, the edge guides, and
  `make_figure(binned=True)` drawing the same values as the line view.
- `test_default_shells.py` **[done]** — pins the default radial binning (hard rule 10)
  on `RunConfig().shells.shell_edges`.
- `__init__.py` — present so `from tests.test_geometry import …` resolves.

### `notebooks/` — exploration only; nothing load-bearing

- `04_first_mdpl2_run.ipynb` **[done]** — first `shell_dipole` run on real MDPL2 halos;
  pre-refactor, still carries an inline duplicate of the pipeline (documented exception to
  the graduation rule below).
- `05_velocity_centered_dipole.ipynb` **[done]** — exploratory twin of
  `scripts/plot_velocity_centered_dipole.py`; the model notebook for the working model.
- `06_velocity_frame_comparison.ipynb` **[done]** — exploratory twin of
  `scripts/plot_velocity_frame_comparison.py`; executed, outputs kept.
- `07_redshift_space_comparison.ipynb` **[done]** — exploratory twin of
  `scripts/plot_redshift_space_comparison.py`; not executed, outputs cleared.
- `DM_simulation.ipynb` **[done]** — notebooks 06 and 07 re-run on the Gadget-4 particle
  snapshot via `pipeline.dm_snapshot`'s loaders; every other stage is the same library
  function, including §C's five robustness tests (`pipeline.robustness`) on a shortened
  r ≤ 10 ladder and §D's frame-to-frame ratios (`pipeline.frame_ratios`). No script twin.
  Executed, outputs kept.
- `08_halo_class_comparison.ipynb` **[done]** — exploratory twin of
  `scripts/plot_halo_class_comparison.py`; both comparisons for both center classes,
  seven figures; executed on the full catalog, outputs kept.
- `09_galaxy_bias.ipynb` **[done]** — thin consumer of `pipeline.galaxy_bias` (plus the
  unchanged `velocity_centered` pipeline for the two ζ₁ runs); measures `b` for both
  catalogs; executed on the full catalog, outputs kept. It has no script twin: the
  measurement is a one-off input to the ζ₁ overlay, not a per-run product.
- `10_small_scale_robustness.ipynb` **[done]** — thin consumer of `pipeline.robustness`: the
  five "is this shell real?" tests on the MDPL2 halo field, resolving notebook 05's single
  `[0, 1)` bin into seven on a shortened r ≤ 10 ladder whose inner floor is derived from the
  run's own n̄ and N_c. The halo counterpart of `DM_simulation.ipynb`'s §C, which ran the same
  five tests on the Gadget-4 particle field. No script twin; executed on the full catalog,
  outputs kept.
- `11_real_catalog_audit.ipynb` **[done]** — Stage 1 of the data arm: thin consumer of
  `pipeline.real_catalogs` / `pipeline.real_catalog_audit`; the column dictionary, the traps,
  sky maps, n(cz), the CF4 velocity reconstruction and the σ_u puzzle, and (addendum) the 2MRS
  audit, the three-catalog overlap maps and CF4 by distance method; §13 the peculiar-velocities
  test. No script twin; executed, outputs kept.
- `12_analysis_samples.ipynb` **[done]** — Stage 2: thin consumer of `pipeline.real_catalogs`;
  the Tempel (T) and 2MRS (M) density tracers with their CF4 velocity samples, the duplicate
  tests, the counts against the roadmap, and each pair's sky map and n(cz). No script twin; executed, outputs kept.
- `13_cf4_vpwf_error.ipynb` **[done]** — the CF4 `Vpwf` log₁₀ error, standalone for the
  advisor: notebook 11 §13's test with `Vpds` in place of `Vpec`, plus published `Vpwf`
  against `Vpds` and both rebuilds. Thin consumer of `pipeline.real_catalog_audit` (numbers)
  and `pipeline.vpwf_error_figures` (figures); no script twin; executed, outputs kept.
- `14_redshift_space_positions.ipynb` **[done]** — Stage 3: thin consumer of
  `pipeline.sky_positions` / `pipeline.coordinate_checks`; χ(z), Checks 0–3, the positioned
  samples on one h⁻¹ Mpc axis, the verdict. No script twin; executed, outputs kept.

- `18_estimator_choices_mdpl2.ipynb` **[done]** — thin consumer of `pipeline.estimator_choices`:
  decisions 1–3 of `docs/draft_message_adi_decisions.md` measured on 48 paired MDPL2 mocks
  (8 observers × 6 sky regions), ending in the weights × depth table. No script twin.

### `intuition/` — pedagogical parameter scans; nothing imports from here

Exploratory/teaching notebooks that consume the library and are consumed by nobody. Separate
from `notebooks/` because those are exploratory twins of `scripts/` runs, whereas these have
no script twin and produce no science product.

- `linear_theory_parameter_scans.ipynb` **[done]** — how `b`, `f`, `σ8` and `Ω_m` enter the
  real-space linear ζ₁, via `pipeline.galaxy_bias.zeta_one_linear_prediction`. Demonstrates
  the exact `b f σ8²` degeneracy (33 curves collapse to one at 2.5e-14) and contrasts it
  against `Ω_m`, the only shape parameter. Validates the FFTLog normalization against a
  closed form and brute quadrature, and the MDPL2 box against the integral's k-range.
  Figures in `intuition/figures/`; CAMB spectra cached in `intuition/cache/` (gitignored).

- `linear_theory_redshift_space_scans.ipynb` **[done]** — the redshift-space twin of the
  above: what linear RSD does to ζ₁ in the distant-observer limit (`b → b + 3f/5`, plus a
  new octupole ζ₃ˢ), via `pipeline.galaxy_bias.multipole_shape_integral`. Shows the boost
  is flat in r to 1e-16, the b–f degeneracy breaking, the λ-dial acceptance target
  `1 + 0.6β`, and the `(b + 3f/5) f σ8²` collapse at 2.5e-14. Validates the j₃ FFTLog
  normalization independently of j₁. Figures in `intuition/figures/`.

- `nusser_dipole_real_and_redshift_space.ipynb` **[done]** — thin consumer of
  `dvcorr.theory`: the Górski functions, the corrected Nusser eq. (17) and the exact `j₂`
  cancellation (with the printed-sign negative control), the `f`/`σ8`/`b` scalings and
  collapse, and a reproduction of Nusser's Fig. 1 (all five curves) with the wide-angle
  geometry validated by its own `r_obs⁻²` convergence. Also the demonstration that mcfit's
  default FFTLog bias fails at `k_power ≠ 1`. Figures are cell outputs; nothing is written
  to `intuition/figures/`.

### `roadmap_site/` — the roadmap as a local HTML page; not part of `dvcorr`

- `build_roadmap.py` **[done]** — renders `docs/real_data_roadmap.md` into `roadmap.html`;
  the stage-metadata format is in its docstring. Imports nothing from `dvcorr`. The page
  and `roadmap_assets/` (plots, vendored KaTeX and fonts) are gitignored.

### `Imports from old repo/` — reference dump, read only

Not a package, not importable. Copy and adapt deliberately (hard rule 0). `vector3d.py`,
`overdensity.py`, `masks.py`, `data_loader.py` are the pieces most likely worth porting.

---

## Cross-cutting contracts

Statements below span more than one file, or refine a CLAUDE.md hard rule. Nothing here
duplicates a single module's own docstring.

**PBC / carving contract (refines hard rule 3).** `geometry.py`'s primitives, and every
estimator built on them (`shell_dipole.py`, `velocity_frame_dipole.py`), do **not** apply
the minimum-image convention — they are plain Euclidean geometry on whatever coordinates
they are handed. Periodicity is discharged upstream, once, at the carving step:
`dvcorr.pipeline.velocity_centered.load_and_carve` (and `load_and_carve_buffered` in the
redshift-space pipeline, and `pipeline/dm_snapshot.py`'s two particle-snapshot loaders)
carve a sub-volume around the observer and hand down coordinates
already the nearest image of their center, continuous with it. Re-adding a minimum-image
reduction inside `geometry.py` or an estimator would silently corrupt already-unwrapped
separations — it would look like a fix and would in fact wrap a legitimate neighbor back
across the box. The only obligation the primitives themselves enforce is that no shell
may exceed `conventions.MAX_ANALYSIS_RADIUS = BOX_SIZE / 2`, beyond which the nearest
image is not unique and the carving itself is ill-defined.

**The r = 0 coincident pair is excluded, at every binning.** All four sites that bin a
separation into shells — `shell_dipole` and `velocity_centered_shell_dipole` in
`estimators/shell_dipole.py`, `velocity_frame_shell_dipole` in
`estimators/velocity_frame_dipole.py`, and `_ids_by_shell` in
`pipeline/redshift_space_comparison.py` — carry an `r_mag > 0` term in their in-range
mask. A zero-length separation has no direction, so `geometry.unit_vector` returns a zero
row and its µ comes out 0: an ordinary-looking cosine that never disturbs the dipole but
does enter `pair_count` and the monopole as a **self-correlation rather than a
correlation**, inflating exactly the occupancy hard rule 6 has the monopole diagnose. This
was incidental protection while every binning began above zero;
`ShellConfig.include_zero_bin` makes `shell_edges[0] == 0` a production binning, and since
centers are subsampled *from* the tracer array there is then exactly one such pair per
center. The term is unconditional, not gated on `shell_edges[0] == 0`, so the guarantee
holds for any binning and cannot be undone by a config change. A new binning site inherits
this obligation.

**A null is R realizations, never one.** Every null in the package is reported as an
across-realization *mean* with the across-realization *standard deviation* as its band
(`NormalizedDipole.zeta_hat_shuffle` / `.null_spread_shuffle`), built from
`RunConfig.n_null_realizations` child seeds spawned off the config's null seed by
`null_realization_seeds`. `normalize_stacked_dipole` takes `(R, B)` stacks and rejects a
single `(B,)` realization outright. This is affordable only because no null costs an
estimator pass: the observer frame recombines `per_center_amplitude`, and the velocity
frame recombines `VelocityFrameShellDipoleResult.per_center_direction_sum` — the per-shell
vector sum Σ n̂_i, which projects exactly onto any axis because Y₁₀ is linear in the
direction cosine. A new null construction inherits both halves: build it as a
recombination, and hand up R of them.

**n̄ is the box mean, not the carve's density.** The eq. 24 denominator
`expected_shell_occupancy(n_bar, edges)` = n̄·V_b is fed one n̄ throughout:
`pipeline/velocity_centered.box_number_density(n_total)` — the catalog's post-cut halo
count over `BOX_SIZE**3` (on the particle-snapshot path,
`pipeline/dm_snapshot.snapshot_number_density(n_total, box)`: identical arithmetic against
that box's own side length, and fed the count retained *after* any subsample). Every call site builds it that way
(`CarvedHalos.n_total`, `BufferedCarve.n_total`), and no stage function derives it
internally: the three normalize stages (`normalize_result`, `normalize_comparison`,
`normalize_redshift_comparison`) all take n̄ as an argument, so the choice stays visible at
the call site. It is deliberately *not* the carved count over the carve's volume: the
sub-volume is one realization of the density field, n̄·(1+δ_sub), and that unknown factor
would multiply every shell of ζ̂₁ flat in r. The box mean is exact here because the box is
the whole universe of the simulation, and being carve-blind it also removes the
count/radius mismatch the buffered carve in `redshift_space_comparison.py` used to expose.
The one remaining obligation: the count must be the *same population* that enters the
shells — post mass/subhalo cut, pre-carve.

**Two boxes, one frozen set of conventions.** `conventions.py` is frozen around MDPL2:
`BOX_SIZE` = 1000, hence `MAX_ANALYSIS_RADIUS` = 500 and `OBSERVER_POSITION` = box centre
of *that* box. `data/DM_simulation.hdf5` is a 300 h⁻¹ Mpc box, so all three are wrong for
it — and hard rule 1 forbids editing them to suit one dataset. None of the three has to be
edited, because none is load-bearing on that path: every pipeline stage downstream of the
loaders takes `observer` and `n_bar` as explicit arguments, so `pipeline/dm_snapshot.py`
passes different **values** to parameters that already exist rather than redefining
anything. The one thing that genuinely cannot be inherited is the ceiling: the estimators'
`MAX_ANALYSIS_RADIUS` check is against 500, which every radius in a 300 h⁻¹ Mpc box passes
trivially, so it is *inert* there rather than wrong. `dm_snapshot.check_run_geometry`
supplies the tighter, box-specific ceiling (`SnapshotBox.max_analysis_radius` = 150) and
must be called with the largest radius a run actually carves at — the **buffered** radius,
not `sub_volume_radius`, on the redshift-space path. A tighter guard layered on top of the
frozen one is not a weakening of it. Any future non-MDPL2 box follows this pattern:
a loader module, no edit to `conventions.py`.

**Catalog contract.** Two MDPL2 catalogs are supported and neither supersedes the other:
`CATALOG_FULL` (~127M halos, down to 2 particles, subhalos included) and `CATALOG_MVIR12`
(4,093,751 distinct halos at m_vir ≥ 1e12). A run names one in its `CatalogConfig`, and
`_load_all_halos` is the only place that name becomes arrays. The CSVs are the source of
truth; the pipeline reads the **Parquet** files `pipeline/catalog_conversion.py` writes
from them, and both catalogs are written with one identical schema so the loader has a
single code path. `CATALOG_FULL` filtered at `mvir ≥ 1e12` with subhalos excluded
reproduces `CATALOG_MVIR12` exactly — asserted by `tests/test_catalog_equivalence.py`,
which is what keeps the two interchangeable.

One column is derivable from only one of them. `num_of_subhalos` (how many halos name this
one as their `pid`) cannot be read off the row it describes — the answer lives in every
*other* row — so conversion tallies the whole `pid` column in a separate first pass. A
catalog pre-cut to `pid == -1` has no subhalos left to tally, so `CATALOG_MVIR12` carries the
`NUM_OF_SUBHALOS_UNKNOWN` sentinel rather than a `0` that would falsely assert its halos host
none. The shared-schema claim above still holds — both files have the column, at the same
dtype — but its *contents* are meaningful in `CATALOG_FULL` alone, and
`pipeline/halo_class_comparison.py` is the only consumer, refusing the other catalog by name.
Because the sentinel is the one place the two files disagree where both could otherwise
answer, adding any further derived column must resolve the same question: is it a fact about
the row, or about the catalog the row came from?

**Box coordinates are half-open: [0, `BOX_SIZE`).** Rockstar emits a small number of halos
with a coordinate at exactly `BOX_SIZE` (196 rows in the raw full catalog, 0 in the pre-cut
one) — the same point as `0.0` under PBC, but a different representative, which made the two
files disagree on shared halos. Conversion folds every position with `np.mod`, adopting the
pre-cut catalog's convention; the fold is exact and a no-op on interior coordinates.
Downstream code may therefore rely on the half-open interval, and
`test_box_coordinates_are_half_open` is what keeps that true. Any catalog reaching the
pipeline by some other route must be folded the same way.

**The seeded draw selects halos, not file rows.** `draw_candidates_from_arrays` sorts the
carved population into a canonical order — lexicographic on box-folded position — before
indexing it with `rng.choice`. Without that, the seed fixes a set of row *numbers*, and
the two catalogs' different tie orders make the same seed select different halos from the
identical population (measured: 291 of 4000 in common, multipoles differing ~1σ per shell).
With it, the same halos give the same centers whichever file they were read from, so a
comparison between the two catalogs isolates the catalogs rather than the sampling. The
folding is a canonicalization of *identity*, not a minimum-image reduction, and never
reaches the coordinates handed to an estimator — it is belt-and-braces now that conversion
folds at ingest, and the guarantee for any population that did not come through it. Asserted
synthetically in `test_velocity_centered_dipole.py` and
against the real files in `test_catalog_equivalence.py`. Two runs over the same halos in
different array order still differ at ~1e-16 in the dipole, from float addition order.

**Optional dependencies are lazy, and one of them is awkward to build.** Everything under
`dvcorr` imports only the `pyproject.toml` `dependencies` list at module import time. The
four extras in the `bias` group — Corrfunc, colossus, camb, mcfit — are imported *inside*
the functions of `pipeline/galaxy_bias.py` that use them, so importing that module, and
running the tests that do not exercise those paths, works on a machine without them.
`theory/*` follows the same rule for `mcfit` and `scipy`, so the whole subpackage imports
and its pure-algebra surface (`dipole_amplitude`, `kaiser_dipole_bias`, `dipole_boost`,
`convention_factor`) is usable with neither installed. Two
build traps are worth recording because both fail late and confusingly:

- Corrfunc ships no wheels and needs **GSL at build time**, and the GSL must be a **shared**
  build. A static GSL (`--disable-shared`) is not `-fPIC` and the final link of Corrfunc's
  extension dies on `relocation R_X86_64_PC32 ... can not be used when making a shared
  object` — after several minutes of successful compilation.
- On Ubuntu, `/usr/include/python3.10/numpy` may hold NumPy 1.x headers from the system
  `python3-numpy`. Corrfunc's `common.mk` puts `$(PYTHON_INCL)` **before**
  `$(NUMPY_INCL_FLAG)`, so those win over the venv's NumPy 2 headers and the extension
  builds cleanly and then raises `_ARRAY_API not found` on first use. Fix by swapping the
  two on `common.mk`'s `export PYTHON_CFLAGS` line in an unpacked sdist and installing
  from that directory. `CFLAGS=-I<numpy include>` does **not** fix it.

**The ζ₁ normalization has an absolute, estimator-free reference.**
`pipeline/galaxy_bias.measure_velocity_density_correlation` measures
`C(r) = <delta_h(x+r) v(x).rhat>` straight from halo pairs — no observer, no carve, no shared
code with `estimators/` — and the pipeline's normalized `zeta_hat` equals `C(r)/3`, the
`<mu**2> = 1/3` of a uniform shell. That same 1/3 is what turns linear theory's `1/(2 pi^2)`
into the `1/(6 pi^2)` of `zeta_one_linear_prediction`, so the three quantities close on each
other and any one of them can be checked against the other two. Measured on `CATALOG_FULL`:
`3 * zeta_hat` tracks `C` to a few percent over 20–50 h⁻¹ Mpc, and both sit ~6% below linear
theory. Anything that changes the estimator's normalization must move this agreement, which
is what makes it a gate rather than a curiosity.

**Import layering.** `conventions.py` and `geometry.py` are leaf modules: no intra-project
imports (their docstrings name each other but do not import them). `config/*` imports only
`conventions`. `theory/*` imports `conventions` and `config` and **nothing else under
`dvcorr`** — the dependency with `pipeline` runs one way only, `pipeline.galaxy_bias`
importing `theory.transforms` (lazily, inside the two functions that need it) and never the
reverse. `estimators/*` import `conventions` and `geometry`; `velocity_frame_dipole.py`
additionally imports `core_center_mask`/`real_y10` from `shell_dipole.py` rather than
redefining them. `pipeline/velocity_centered.py` is the shared base of `pipeline/`: it
imports `config` and `estimators`, and both comparison pipelines
(`velocity_frame_comparison.py`, `redshift_space_comparison.py`) import their shared
machinery (`RunConfig`, `SharedCenterSet`, `select_shared_centers`, `_load_all_halos`,
`NormalizedDipole`, `normalize_stacked_dipole`, `matched_gaussian_sample`,
`shell_dipole_norm_scale`, `_binning_description`) from it — **neither comparison
pipeline imports from the other**. `scripts/` and `notebooks/` import from `dvcorr.pipeline`/`dvcorr.config`
/`dvcorr.conventions`; nothing under `src/dvcorr/` ever imports from `scripts/` or
`notebooks/` — the dependency runs only one way.

**Every null gets its own random stream.** Seeds are allocated once, across all three
pipelines, and no two collide: `seed` = 42 (candidate centers), `shuffle_seed` = 43,
`ComparisonRunConfig.axis_null_seed` = 44, `RedshiftSpaceRunConfig.redshift_shuffle_seed`
= 45, `RunConfig.gaussian_null_seed` = 46,
`ComparisonRunConfig.velocity_gaussian_null_seed` = 47,
`RedshiftSpaceRunConfig.redshift_gaussian_null_seed` = 48, and the estimator-choice study's
`EstimatorChoicesConfig` streams 51–54 (centers, noise, thinning, randoms). This is a contract rather than
a per-file detail because the configs inherit across modules and a collision would not
raise — it would quietly correlate two curves the figures present as independent nulls.
Pinned by `tests/test_velocity_centered_dipole.py::test_every_null_in_the_three_pipelines_gets_its_own_seed`;
a new null adds the next integer and extends that test.

Which construction each of those seeds drives is the owning module's business, not this
file's — but the one fact that spans them: every frame carries **two** nulls, its own
primary one plus a matched-Gaussian draw (`matched_gaussian_sample`) built at the
sample's own mean and ddof=1 spread, so the pair differs only in distribution shape.

**One FFTLog, and its bias is derived rather than defaulted.**
`theory/transforms.bessel_moment` is the only Hankel transform in the package;
`pipeline/galaxy_bias.multipole_shape_integral` is its `k_power = 1` case and delegates.
The reason it is one function rather than several is that both of mcfit's traps have to be
disarmed exactly once. The *phase*: `P2xi(l=ell)` carries an `i**ell`, so taking `Im(...)`
is right at `ell = 1`, negated at `ell = 3`, and zero at even `ell` — passing mcfit's `n`
argument makes it drop the phase and removes the decision. The *bias*: FFTLog transforms
`k**-q F(k)`, and `q` must sit both inside the `j_ell` Mellin strip (`-ell < q < 2`) and
between the integrand's two asymptotic slopes. mcfit's default is tuned for its own
`k**3 P(k)`; at `k_power = -1` on a CDM spectrum it lands outside the `ell = 1` strip and
returns an answer wrong by a factor of ~10⁵, **with the wrong sign and no warning**.
`fftlog_tilt` measures the spectrum's own endpoint slopes (the two-point segments, the same
ones `extrap=True` extends by) and takes the midpoint of the admissible window, raising when
that window is empty — which is exactly when the integral diverges. With it, every
closed-form check in `tests/test_theory.py` returns ~1e-12 where the default managed ~1e-5.
Any new `(ell, k_power)` pair inherits this: add it to that test's closed-form table, and do
not accept a loose tolerance as a fact about FFTLog.

**`y = 0` is exact, and is never on the FFTLog grid.** A FFTLog output grid is
logarithmic, so it cannot contain zero at any resolution — but every quantity has a closed
form there, and `theory/transforms.py` returns it rather than interpolating (which used to
give a silent NaN). `M_ell^p(0) = 0` for `ell >= 1`; `M_0^p(0) = Int k^p P dk`
(`zero_separation_moment`); `A(0) = B(0) = 0`; and the one exception,
`psi_perp_integral(0) = Int P dk / (6 pi^2)` — finite and non-zero, being `sigma_v^2 / f^2`,
the common zero-lag value of `Psi_perp` and `Psi_par` (the velocity correlation tensor is
isotropic at zero lag). Two consequences bind on callers: a negative `y` raises, and any
RATIO of two predictions must exclude `y = 0`, since both dipoles vanish there and the ratio
is `0/0` even though each side is exact.

**Two conversions separate `dvcorr.theory` from the pipeline, and they are different
things.** *Orientation* is a factor `(-1)**ell`
(`conventions.nusser_multipole_sign`): Nusser's `y` runs velocity → density, the project's
`r` runs density → velocity, so `theory.dipole.xi_udelta_dipole` is positive for infall
where `xi_Tu,1` is negative. *Normalization* is a factor `2*ell + 1`
(`theory.dipole.CONVENTION_NUSSER` / `CONVENTION_STANDARD`): Nusser omits it, the community
standard carries it. The pipeline's `zeta_hat` already uses **Nusser's** normalization — the
eq. 24 denominator carries the `<mu**2> = 1/3` of a uniform shell and no `(2 ell + 1)` —
which is why `galaxy_bias.zeta_one_linear_prediction` equals
`xi_udelta_dipole(..., space=SPACE_REAL, convention=CONVENTION_NUSSER)` exactly, with no
factor of 3 anywhere. Neither factor is ever applied inside a theory function or an
estimator; both are applied at the call site, explicitly.

**Matplotlib backend discipline.** Only the three `scripts/*.py` entry points call
`matplotlib.use("Agg")`, and each does so before importing its pipeline module. No module
under `dvcorr.pipeline` ever calls `matplotlib.use`, so a notebook importing a pipeline
module directly keeps whatever backend it already has (e.g. inline).

**Library, scripts, notebooks — one source of truth, two thin consumers.**
`src/dvcorr/` holds every piece of reusable logic — geometry, estimators, pipeline stage
functions, plotting helpers — and is the only place it is defined. `scripts/` are thin,
headless, reproducible drivers: orchestration only, no algorithm, run as
`python -m scripts.<name>`. `notebooks/` are interactive exploration and presentation:
they import the same library stage functions and add plots/narrative, never reimplementing
pipeline logic (`05_velocity_centered_dipole.ipynb` is the model; `04_first_mdpl2_run.ipynb`
predates the pattern and is the documented exception). **Graduation rule:** a function
written in a notebook or script that is worth reusing moves into `src/dvcorr/` and is
imported back — a script or notebook is never the definition site.
