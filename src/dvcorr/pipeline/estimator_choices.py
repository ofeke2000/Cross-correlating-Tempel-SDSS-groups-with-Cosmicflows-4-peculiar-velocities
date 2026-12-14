"""
estimator_choices.py
--------------------
MDPL2 tests of the three estimator choices that `docs/draft_message_adi_decisions.md`
puts to Adi before the sky estimator (Stage 5) is written:

1. **Weights** of the velocity centers: w = 1 (Nusser), inverse variance
   w = 1/(sigma_u^2 + sigma_*^2), and the FKP-like family
   w = 1/(sigma_u^2 + sigma_v^2) between them.
2. **Normalization** on a selected sky: each center by its own expected count
   (per center), or one ratio of sums over all centers.
3. **Depth cuts** in cz.

In the box the true u of every center is known, so each choice is scored on
its total error and bias against the noise-free truth, not on a noise proxy.

The mechanism: one estimator pass, many recombinations
------------------------------------------------------
`dvcorr.estimators.shell_dipole.velocity_centered_shell_dipole` returns, per
center, the l = 1 sum A along the flow-signed axis z_hat = sign(u) n_hat_V and
the signed u. The LINE-OF-SIGHT amplitude

    a_alpha,b = sign(u_alpha) * A_alpha,b          (`line_of_sight_amplitude`)

depends on geometry and tracers only, never on the velocity, and the estimator's
numerator is |u| A = u a. So for any noisy velocity u_obs and any weights w,

    zeta_b(w, u_obs) = [sum_alpha w u_obs a_alpha,b / sum_alpha w] / (Y10 nbar V_b)

which at w = 1 and u_obs = u is exactly `normalize_stacked_dipole`'s zeta_hat
(`weighted_stack`; pinned in tests/test_estimator_choices.py). Noise draws,
weights, depth cuts and sky regions are therefore all recombinations of ONE
pass per observer. The same holds on a selected sky, with a data pass and a
random pass on the same centers (`masked_stack`). The estimator is called,
never edited, and no sign is touched (hard rules 1-2).

The mock (all numbers in `EstimatorChoicesConfig`)
--------------------------------------------------
- Halos: distinct MDPL2 halos above the resolution floor
  (`RESOLVED_PARTICLE_COUNT` particles) are the velocity-center population,
  dense enough to match CF4's n(R) everywhere but the inner 10 h^-1 Mpc; those
  at mvir >= `tracer_mass_min` are the density tracers, with nbar their box mean
  (docs/architecture.md, n-bar contract).
- Observers on a lattice (`dvcorr.mocks.observers.observer_lattice`), each with
  a periodic carve of radius survey depth + r_max (hard rule 3).
- Each observer's sky split into equal-area regions of about the SDSS cap's
  size; one (observer, region) is one MOCK. Mocks of one observer share the
  observer and overlap at the region boundaries, and different observers'
  spheres overlap: they are not independent. Every option is evaluated on the
  same mocks and the same noise draws, so the comparisons are paired.
- Centers per region drawn to the real Stage 2 T centers' histogram in
  R = chi(Vcmb), scaled by region area over footprint area.
- Noise: u_obs = u + sigma z, sigma = `distance_error_fraction` * aH * R, z
  standard normal; positions stay real space (as CF4 centers sit at chi(Vcmb)).
- Section 2's selection: tracers thinned at random by the shape of Tempel's
  n(R) (`relative_radial_selection`, with the Local Supercluster excess inside
  `selection_reference_min_radius` treated as structure, not selection), cut at
  the survey depth and to the region; randoms with the same selection. Random
  thinning keeps the bias constant, so the complete field on the same centers is
  the truth.

Seeds: `center_draw_seed` 51, `noise_seed` 52, `thinning_seed` 53,
`random_seed` 54, each combined with (observer, region) into its own stream.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from dvcorr import conventions
from dvcorr.config import (
    CatalogConfig,
    CosmologyConfig,
    PathsConfig,
    SampleConfig,
    ShellConfig,
    comoving_distance_h_units,
    scale_factor_hubble,
)
from dvcorr.config.shells import volume_weighted_shell_radii
from dvcorr.estimators.shell_dipole import (
    expected_shell_occupancy,
    real_y10,
    velocity_centered_shell_dipole,
)
from dvcorr.mocks.observers import (
    SkyRegions,
    draw_radially_matched,
    observer_lattice,
    periodic_carve,
    radial_selection_randoms,
    selected_shell_volume,
    selected_volume,
    shell_completeness,
    shell_volume_fraction_counts,
    sky_region_index,
    thin_by_radial_selection,
)
from dvcorr.pipeline.shell_plotting import draw_shell_series, finish_shell_axis
from dvcorr.pipeline.velocity_centered import (
    RunConfig,
    _load_all_halos,
    box_number_density,
    shell_dipole_norm_scale,
)

#: Normalization modes of `masked_stack`.
MODE_PER_CENTER = "per_center"
MODE_RATIO_OF_SUMS = "ratio_of_sums"
VALID_MODES = (MODE_PER_CENTER, MODE_RATIO_OF_SUMS)

#: The truth on the complete field, and its version reweighted per shell by
#: w E_alpha,b: the effective weights of the ratio of sums, so that the
#: ratio of sums is compared against a truth that weights centers the same way.
LABEL_TRUTH = "truth (complete field)"
LABEL_TRUTH_WE = "truth (complete field), weights w E"

#: The per-center variant normalized by the finite random catalog's own counts.
LABEL_PER_CENTER_RANDOM_E = "per center, E from randoms"

#: Bumped whenever the per-observer pass logic changes, so a cached .npz from
#: older code is never read back (hard rule 7's existence check is keyed on it).
CACHE_SCHEMA_VERSION = 2

#: The config fields that change what `run_observer` computes; only these key
#: the cache, so changing an analysis-only knob does not redo the passes.
_PASS_FIELDS = (
    "catalog", "tracer_mass_min", "shells", "min_center_speed", "region_nside",
    "region_pixel_groups", "random_oversampling", "completeness_directions",
    "expected_count_directions", "expected_count_radii", "center_draw_seed",
    "thinning_seed", "random_seed",
)

#: sigma_v of the w = 1 limit of the FKP-like family.
SIGMA_V_UNIFORM = np.inf


def _y10_norm() -> float:
    """sqrt(3/4pi), the Y_10 normalization, from its one definition site:
    `real_y10` at a direction cosine of 1."""
    return float(real_y10(np.ones(1))[0])


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _center_catalog() -> CatalogConfig:
    return CatalogConfig(
        mass_min=conventions.RESOLVED_PARTICLE_COUNT * conventions.PARTICLE_MASS,
        include_subhalos=False,
    )


@dataclass
class EstimatorChoicesConfig:
    """Every number of the estimator-choice study (hard rule 4).

    Attributes
    ----------
    catalog : CatalogConfig
        The halos read: the velocity-center population. Default: `full`,
        distinct halos with >= `RESOLVED_PARTICLE_COUNT` particles.
    tracer_mass_min : float
        mvir floor of the density tracers, h^-1 M_sun (>= catalog.mass_min).
        1e12 reproduces the `mvir12` population, on which
        `ShellConfig.sigma_star` was measured.
    shells : ShellConfig
        Radial shells; the default ladder (hard rule 10).
    min_center_speed : float
        |u| below which a center is dropped, km/s: its flow axis, and so its
        line-of-sight amplitude, is undefined (`RunConfig.min_center_speed`).
    observers_per_axis : int
        Observer lattice size; 2 gives 8 observers.
    region_nside : int
    region_pixel_groups : tuple of tuple of int
        Sky regions (`SkyRegions`): six edge-connected pairs of nside = 1
        pixels, 1/6 of the sky each.
    radial_bin_width : float
        h^-1 Mpc; bins of the target center n(R) and of the selection shape.
    selection_reference_min_radius : float
        h^-1 Mpc. Tempel's n(R) is normalized to its peak beyond this radius
        and set to 1 inside it: the excess there is the Local Supercluster,
        structure rather than selection.
    distance_error_fraction : float
        sigma_u / (aH R): the 20% distance error.
    n_noise_draws : int
        Noise realizations per mock.
    sigma_v_grid : tuple of float
        km/s; the FKP-like scan between inverse variance (sigma_* =
        `shells.sigma_star`) and w = 1 (sigma_v = inf), both added
        automatically.
    depth_cz_edges : tuple of float
        km/s; differential depth shells between consecutive edges, and
        cumulative cuts at each interior and the last edge plus "no cut".
    fit_min_radius : float
        h^-1 Mpc; shells whose inner edge is below this are left out of the
        amplitude fit.
    random_oversampling : float
        Randoms per selected tracer in Section 2. They enter only the
        random mu-correction (linear in the randoms, so unbiased at any
        oversampling) and the "E from randoms" comparison variant.
    expected_count_directions, expected_count_radii : int
        Quadrature points per shell for the expected counts
        (`selected_shell_volume`).
    n_masked_observers : int
        Observers (the first ones of the lattice) that also get Section 2's
        selected-sky passes.
    completeness_directions : int
        Points on the r_max sphere used to tell edge centers from interior
        ones (`shell_completeness`).
    center_draw_seed, noise_seed, thinning_seed, random_seed : int
        Base seeds, each combined with (observer, region).
    cache_subdir : str
        Under `PathsConfig.output_dir`; one .npz per observer (rule 7).
    """

    catalog: CatalogConfig = field(default_factory=_center_catalog)
    tracer_mass_min: float = 1e12
    shells: ShellConfig = field(default_factory=lambda: RunConfig().shells)
    min_center_speed: float = field(default_factory=lambda: RunConfig().min_center_speed)
    observers_per_axis: int = 2
    region_nside: int = 1
    region_pixel_groups: tuple[tuple[int, ...], ...] = ((0, 4), (1, 5), (2, 6), (3, 7), (8, 9), (10, 11))
    radial_bin_width: float = 10.0
    selection_reference_min_radius: float = 30.0
    distance_error_fraction: float = 0.2
    n_noise_draws: int = 200
    sigma_v_grid: tuple[float, ...] = (500.0, 1000.0, 2000.0, 4000.0, 8000.0)
    depth_cz_edges: tuple[float, ...] = (0.0, 10000.0, 20000.0, 30000.0)
    fit_min_radius: float = 8.0
    random_oversampling: float = 5.0
    expected_count_directions: int = 64
    expected_count_radii: int = 4
    n_masked_observers: int = 2
    completeness_directions: int = 192
    center_draw_seed: int = 51
    noise_seed: int = 52
    thinning_seed: int = 53
    random_seed: int = 54
    cache_subdir: str = "estimator_choices"

    def __post_init__(self) -> None:
        if self.catalog.mass_min is not None and self.tracer_mass_min < self.catalog.mass_min:
            raise ValueError(
                "EstimatorChoicesConfig: tracer_mass_min must be >= catalog.mass_min; "
                "tracers are a subset of the loaded population."
            )
        if self.catalog.include_subhalos:
            raise ValueError("EstimatorChoicesConfig: centers and tracers are distinct halos.")
        if self.n_noise_draws < 2:
            raise ValueError("EstimatorChoicesConfig: n_noise_draws must be >= 2 (a spread).")
        if self.n_masked_observers > self.observers_per_axis**3:
            raise ValueError("EstimatorChoicesConfig: more masked observers than observers.")
        if list(self.depth_cz_edges) != sorted(self.depth_cz_edges):
            raise ValueError("EstimatorChoicesConfig: depth_cz_edges must increase.")

    @property
    def regions(self) -> SkyRegions:
        return SkyRegions(self.region_nside, self.region_pixel_groups)

    @property
    def observers(self) -> np.ndarray:
        """(N_obs, 3) observer positions."""
        return observer_lattice(self.observers_per_axis)

    def fit_mask(self) -> np.ndarray:
        """(B,) bool: the shells entering the amplitude fit.

        isclose, because the log ladder's edges are 0.5 * sqrt(2)**n in floating
        point and the edge meant to be 8 comes out a rounding error below it.
        """
        inner = self.shells.shell_edges[:-1]
        return (inner > self.fit_min_radius) | np.isclose(inner, self.fit_min_radius)


# ---------------------------------------------------------------------------
# Inputs measured on the real catalogs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StudyInputs:
    """What the mocks take from the real Stage 2 samples.

    Attributes
    ----------
    radial_edges : ndarray, shape (K + 1,)
        h^-1 Mpc, from 0 to `survey_depth`.
    center_target_counts : ndarray, shape (K,)
        Wanted CF4-like centers per radial bin in ONE region: the real T
        centers' histogram times region area / footprint area.
    tracer_keep_probability : ndarray, shape (K,)
        phi(R), the selection shape of Section 2 (peak 1).
    survey_depth : float
        Largest Tempel tracer distance, h^-1 Mpc (the z = 0.1 edge).
    carve_radius : float
        survey_depth + r_max: every center's full shell fits in the carve.
    footprint_sky_fraction : float
        Area of the occupied SDSS footprint pixels over the full sky.
    real_center_radius : ndarray, shape (N_real,)
        Distances of the real T centers, for the n(R) check figure.
    depth_radius_edges : ndarray, shape (len(depth_cz_edges),)
        `depth_cz_edges` as chi(cz / c), h^-1 Mpc, with Tempel's Omega_m (the
        mapping of the data positions, `sky_positions.cf4_positions`).
    """

    radial_edges: np.ndarray
    center_target_counts: np.ndarray
    tracer_keep_probability: np.ndarray
    survey_depth: float
    carve_radius: float
    footprint_sky_fraction: float
    real_center_radius: np.ndarray
    depth_radius_edges: np.ndarray


def cz_to_radius(cz: np.ndarray, cosmology: CosmologyConfig | None = None) -> np.ndarray:
    """chi(cz / c) in h^-1 Mpc, as the data positions are built (Tempel's Omega_m).

    Parameters
    ----------
    cz : ndarray, shape (N,), km/s, >= 0

    Returns
    -------
    ndarray, shape (N,)
    """
    cosmology = cosmology or CosmologyConfig()
    z = np.asarray(cz, dtype=float) / conventions.SPEED_OF_LIGHT
    return comoving_distance_h_units(z, cosmology.Om0_TEMPEL)


def study_inputs(
    cfg: EstimatorChoicesConfig,
    paths: PathsConfig | None = None,
    cosmology: CosmologyConfig | None = None,
    samples: SampleConfig | None = None,
) -> StudyInputs:
    """Read the real T sample's center n(R) and tracer selection shape.

    Builds the Stage 2/3 samples exactly as notebook 14 does (the occupied
    SDSS pixels, `select_cf4_velocities`, `sky_positions`), drops the velocity
    centers without a position, and turns them into the mock targets.

    Returns
    -------
    StudyInputs
    """
    # Imported here: only this function reads the real catalogs.
    import healpy as hp

    from dvcorr.pipeline import sky_positions as sp
    from dvcorr.pipeline.real_catalogs import (
        collapse_tempel_groups,
        footprint_pixels,
        load_cf4_groups,
        load_cf4_velocities,
        load_tempel_galaxies,
        select_cf4_velocities,
        select_tempel_tracers,
    )

    paths = paths or PathsConfig()
    cosmology = cosmology or CosmologyConfig()
    samples = samples or SampleConfig()

    tempel = load_tempel_galaxies(paths)
    pixels = footprint_pixels(tempel.table["RA"], tempel.table["DE"], samples.footprint_nside)
    footprint_fraction = np.unique(pixels).size / hp.nside2npix(samples.footprint_nside)
    tracers = sp.tempel_positions(
        select_tempel_tracers(collapse_tempel_groups(tempel), samples), cosmology
    )
    cf4 = sp.cf4_positions(
        select_cf4_velocities(
            load_cf4_velocities(paths), load_cf4_groups(paths), pixels, samples
        ).table,
        cosmology,
    )
    center_radius = cf4.loc[cf4.has_position, "s"].to_numpy(dtype=float)
    tracer_radius = tracers.loc[tracers.has_position, "s"].to_numpy(dtype=float)

    depth = float(tracer_radius.max())
    if center_radius.max() > depth:
        raise ValueError("study_inputs: a CF4 center lies beyond the Tempel depth.")
    edges = np.append(np.arange(0.0, depth, cfg.radial_bin_width), depth)

    counts, _ = shell_volume_fraction_counts(center_radius, edges)
    target = counts * cfg.regions.sky_fraction / footprint_fraction

    phi = _selection_shape(tracer_radius, edges, cfg.selection_reference_min_radius)

    return StudyInputs(
        radial_edges=edges,
        center_target_counts=target,
        tracer_keep_probability=phi,
        survey_depth=depth,
        carve_radius=depth + float(cfg.shells.shell_edges[-1]),
        footprint_sky_fraction=footprint_fraction,
        real_center_radius=center_radius,
        depth_radius_edges=cz_to_radius(np.asarray(cfg.depth_cz_edges), cosmology),
    )


def _selection_shape(
    tracer_radius: np.ndarray, edges: np.ndarray, reference_min_radius: float
) -> np.ndarray:
    """phi(R): the tracer density shape, normalized beyond the reference radius."""
    counts, volume = shell_volume_fraction_counts(tracer_radius, edges)
    density = counts / volume
    beyond = edges[:-1] >= reference_min_radius
    phi = np.minimum(1.0, density / density[beyond].max())
    phi[~beyond] = 1.0
    return phi


# ---------------------------------------------------------------------------
# The halo population and the per-observer estimator passes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HaloPopulation:
    """The loaded halos: all are center candidates, `is_tracer` marks tracers.

    Attributes
    ----------
    pos, vel : ndarray, shape (N, 3)
    is_tracer : ndarray, shape (N,), bool
    n_bar : float
        Box-mean tracer density, (h^-1 Mpc)^-3 (`box_number_density`).
    """

    pos: np.ndarray
    vel: np.ndarray
    is_tracer: np.ndarray
    n_bar: float


def load_population(cfg: EstimatorChoicesConfig, paths: PathsConfig | None = None) -> HaloPopulation:
    """Load `cfg.catalog` once and mark the tracers.

    Returns
    -------
    HaloPopulation
    """
    halos = _load_all_halos(paths or PathsConfig(), cfg.catalog)
    is_tracer = halos.mvir >= cfg.tracer_mass_min
    return HaloPopulation(
        pos=halos.pos,
        vel=halos.vel,
        is_tracer=is_tracer,
        n_bar=box_number_density(int(is_tracer.sum())),
    )


@dataclass(frozen=True)
class MaskedPass:
    """Section 2's selected-sky passes, on the same centers as the complete one.

    Rows align with `ObserverRun`'s.

    Attributes
    ----------
    data_los, data_count : ndarray, shape (N_c, B)
        Line-of-sight amplitude and count against the thinned, cut tracers of
        the center's own region.
    random_los, random_count : ndarray, shape (N_c, B)
        The same against that region's randoms.
    alpha_r : ndarray, shape (N_c,)
        N_data / N_random of the center's region.
    expected_count : ndarray, shape (N_c, B)
        Expected selected-tracer count per center and shell, from quadrature:
        N_data * `selected_shell_volume` / `selected_volume` (no random noise).
    completeness : ndarray, shape (N_c,)
        Fraction of the r_max sphere inside the survey (1 = interior).
    """

    data_los: np.ndarray
    data_count: np.ndarray
    random_los: np.ndarray
    random_count: np.ndarray
    alpha_r: np.ndarray
    expected_count: np.ndarray
    completeness: np.ndarray


@dataclass(frozen=True)
class ObserverRun:
    """One observer's centers and their per-center shell sums.

    Attributes
    ----------
    observer : ndarray, shape (3,)
    shell_edges : ndarray, shape (B + 1,)
    n_bar : float
    region : ndarray, shape (N_c,), int
    radius : ndarray, shape (N_c,)
        Distance from the observer, h^-1 Mpc.
    u : ndarray, shape (N_c,)
        True signed radial velocity, km/s.
    los_amplitude, count : ndarray, shape (N_c, B)
        Against the complete tracer field.
    shortfall : ndarray, shape (n_regions, K), int
        Centers wanted but not available, per region and radial bin.
    n_dropped_slow : int
    masked : MaskedPass or None
    """

    observer: np.ndarray
    shell_edges: np.ndarray
    n_bar: float
    region: np.ndarray
    radius: np.ndarray
    u: np.ndarray
    los_amplitude: np.ndarray
    count: np.ndarray
    shortfall: np.ndarray
    n_dropped_slow: int
    masked: MaskedPass | None


def line_of_sight_amplitude(
    per_center_amplitude: np.ndarray, per_center_u: np.ndarray
) -> np.ndarray:
    """a = sign(u) A: the l = 1 sum along n_hat_V instead of the flow axis.

    The estimator's z_hat = sign(u) n_hat_V flips A with the sign of u, so
    sign(u) A is the amplitude along the fixed line of sight, which no longer
    depends on the velocity, and u * a == |u| * A == `per_center_dipole`.

    Parameters
    ----------
    per_center_amplitude : ndarray, shape (N_c, B)
    per_center_u : ndarray, shape (N_c,), signed, nonzero

    Returns
    -------
    ndarray, shape (N_c, B)
    """
    u = np.asarray(per_center_u, dtype=float)
    if np.any(u == 0.0):
        raise ValueError("line_of_sight_amplitude: u = 0 has no flow axis; drop the center first.")
    return np.sign(u)[:, None] * np.asarray(per_center_amplitude, dtype=float)


def _estimator_pass(
    s_centers: np.ndarray,
    v_centers: np.ndarray,
    s_tracers: np.ndarray,
    shell_edges: np.ndarray,
    carve_radius: float,
    observer: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One `velocity_centered_shell_dipole` call; every center must survive.

    Returns (los_amplitude (N_c, B), count (N_c, B), u (N_c,)).
    """
    result = velocity_centered_shell_dipole(
        s_centers, v_centers, s_tracers, shell_edges,
        sub_volume_radius=carve_radius, observer=observer,
    )
    if result.n_centers != s_centers.shape[0]:
        raise RuntimeError(
            "estimator pass: a center failed the core cut; every center must sit "
            "within carve_radius - r_max of the observer."
        )
    los = line_of_sight_amplitude(result.per_center_amplitude, result.per_center_u)
    return los, result.per_center_count, result.per_center_u


def _rng(seed: int, observer_index: int, region: int) -> np.random.Generator:
    """One stream per (base seed, observer, region)."""
    return np.random.default_rng([seed, observer_index, region])


def _cache_path(
    cfg: EstimatorChoicesConfig,
    inputs: StudyInputs,
    observer_index: int,
    masked: bool,
    paths: PathsConfig,
) -> Path:
    """Cache file of one observer, keyed on what the passes depend on.

    The key covers `CACHE_SCHEMA_VERSION`, the `_PASS_FIELDS` of the config,
    the observer position, the masked flag, and the data-derived inputs. It
    cannot see a code change below the version: bump the version then.
    """
    key = hashlib.sha1(f"schema {CACHE_SCHEMA_VERSION}".encode())
    key.update(repr([(f, repr(getattr(cfg, f))) for f in _PASS_FIELDS]).encode())
    key.update(np.ascontiguousarray(cfg.observers[observer_index]).tobytes())
    for arr in (inputs.radial_edges, inputs.center_target_counts, inputs.tracer_keep_probability):
        key.update(np.ascontiguousarray(arr).tobytes())
    key.update(repr((inputs.survey_depth, inputs.carve_radius, masked)).encode())
    tag = "masked" if masked else "complete"
    name = f"observer{observer_index:02d}_{tag}_{key.hexdigest()[:12]}.npz"
    return Path(paths.output_dir) / cfg.cache_subdir / name


def run_observer(
    cfg: EstimatorChoicesConfig,
    population: HaloPopulation,
    inputs: StudyInputs,
    observer_index: int,
    *,
    masked: bool,
    paths: PathsConfig | None = None,
) -> ObserverRun:
    """Carve, draw the CF4-like centers, and run the estimator passes.

    Cache-and-skip (hard rule 7): the arrays are saved under
    `cfg.cache_subdir`, keyed on the config and inputs, and read back when
    present.

    Parameters
    ----------
    cfg : EstimatorChoicesConfig
    population : HaloPopulation
    inputs : StudyInputs
    observer_index : int
        Row of `cfg.observers`.
    masked : bool
        Also run Section 2's selected-sky passes.
    paths : PathsConfig, optional

    Returns
    -------
    ObserverRun
    """
    paths = paths or PathsConfig()
    cache = _cache_path(cfg, inputs, observer_index, masked, paths)
    if cache.exists():
        return _load_run(cache)

    observer = cfg.observers[observer_index]
    regions = cfg.regions
    edges = cfg.shells.shell_edges

    s_all, idx = periodic_carve(population.pos, observer, inputs.carve_radius)
    v_all = population.vel[idx]
    tracer_rows = population.is_tracer[idx]
    s_tracers = s_all[tracer_rows]
    rel = s_all - observer
    r_all = np.linalg.norm(rel, axis=1)
    region_all = np.zeros(r_all.size, dtype=int)
    nonzero = r_all > 0.0
    region_all[nonzero] = sky_region_index(rel[nonzero], regions)

    chosen: list[np.ndarray] = []
    shortfall = np.zeros((regions.n_regions, inputs.center_target_counts.size), dtype=int)
    for k in range(regions.n_regions):
        rows = np.flatnonzero((region_all == k) & nonzero)
        pick, shortfall[k] = draw_radially_matched(
            r_all[rows], inputs.center_target_counts, inputs.radial_edges,
            _rng(cfg.center_draw_seed, observer_index, k),
        )
        chosen.append(rows[pick])
    centers = np.concatenate(chosen)

    n_hat = rel[centers] / r_all[centers, None]
    u_all = np.einsum("ij,ij->i", v_all[centers], n_hat)
    fast = np.abs(u_all) >= max(cfg.min_center_speed, np.finfo(float).tiny)
    n_dropped_slow = int((~fast).sum())
    centers = centers[fast]

    s_c, v_c = s_all[centers], v_all[centers]
    region = region_all[centers]
    los, count, u = _estimator_pass(s_c, v_c, s_tracers, edges, inputs.carve_radius, observer)

    masked_pass = None
    if masked:
        masked_pass = _masked_passes(
            cfg, inputs, observer, observer_index, s_c, v_c, region, s_tracers, regions, edges
        )

    run = ObserverRun(
        observer=observer, shell_edges=edges, n_bar=population.n_bar, region=region,
        radius=r_all[centers], u=u, los_amplitude=los, count=count, shortfall=shortfall,
        n_dropped_slow=n_dropped_slow, masked=masked_pass,
    )
    _save_run(cache, run)
    return run


def _masked_passes(
    cfg: EstimatorChoicesConfig,
    inputs: StudyInputs,
    observer: np.ndarray,
    observer_index: int,
    s_c: np.ndarray,
    v_c: np.ndarray,
    region: np.ndarray,
    s_tracers: np.ndarray,
    regions: SkyRegions,
    edges: np.ndarray,
) -> MaskedPass:
    n_c, n_b = s_c.shape[0], edges.size - 1
    out = {name: np.zeros((n_c, n_b)) for name in ("dl", "dc", "rl", "rc")}
    alpha_r = np.zeros(n_c)
    expected = np.zeros((n_c, n_b))
    completeness = np.zeros(n_c)
    survey_volume = selected_volume(inputs.tracer_keep_probability, inputs.radial_edges, regions)

    rel_t = s_tracers - observer
    r_t = np.linalg.norm(rel_t, axis=1)
    region_t = np.full(r_t.size, -1)
    region_t[r_t > 0.0] = sky_region_index(rel_t[r_t > 0.0], regions)

    for k in range(regions.n_regions):
        rows = np.flatnonzero(region == k)
        if rows.size == 0:
            continue
        in_k = np.flatnonzero(region_t == k)
        keep = thin_by_radial_selection(
            r_t[in_k], inputs.tracer_keep_probability, inputs.radial_edges,
            _rng(cfg.thinning_seed, observer_index, k),
        )
        data = s_tracers[in_k[keep]]
        if data.shape[0] == 0:
            raise RuntimeError(f"observer {observer_index}, region {k}: no tracer survives the selection.")
        n_random = int(round(cfg.random_oversampling * data.shape[0]))
        randoms = radial_selection_randoms(
            n_random, inputs.tracer_keep_probability, inputs.radial_edges, observer,
            regions, k, _rng(cfg.random_seed, observer_index, k),
        )
        dl, dc, _ = _estimator_pass(s_c[rows], v_c[rows], data, edges, inputs.carve_radius, observer)
        rl, rc, _ = _estimator_pass(s_c[rows], v_c[rows], randoms, edges, inputs.carve_radius, observer)
        out["dl"][rows], out["dc"][rows], out["rl"][rows], out["rc"][rows] = dl, dc, rl, rc
        alpha_r[rows] = data.shape[0] / n_random
        expected[rows] = data.shape[0] / survey_volume * selected_shell_volume(
            s_c[rows], observer, edges, inputs.tracer_keep_probability, inputs.radial_edges,
            regions, k, cfg.expected_count_directions, cfg.expected_count_radii,
        )
        completeness[rows] = shell_completeness(
            s_c[rows], observer, float(edges[-1]), inputs.survey_depth, regions, k,
            cfg.completeness_directions,
        )
    return MaskedPass(
        data_los=out["dl"], data_count=out["dc"], random_los=out["rl"],
        random_count=out["rc"], alpha_r=alpha_r, expected_count=expected,
        completeness=completeness,
    )


_RUN_ARRAYS = ("observer", "shell_edges", "region", "radius", "u", "los_amplitude", "count", "shortfall")
_MASKED_ARRAYS = (
    "data_los", "data_count", "random_los", "random_count", "alpha_r", "expected_count", "completeness",
)


def _save_run(path: Path, run: ObserverRun) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: getattr(run, name) for name in _RUN_ARRAYS}
    arrays["n_bar"] = np.array(run.n_bar)
    arrays["n_dropped_slow"] = np.array(run.n_dropped_slow)
    if run.masked is not None:
        arrays.update({f"masked_{n}": getattr(run.masked, n) for n in _MASKED_ARRAYS})
    np.savez(path, **arrays)


def _load_run(path: Path) -> ObserverRun:
    with np.load(path) as f:
        masked = None
        if "masked_alpha_r" in f:
            masked = MaskedPass(**{n: f[f"masked_{n}"] for n in _MASKED_ARRAYS})
        return ObserverRun(
            **{n: f[n] for n in _RUN_ARRAYS},
            n_bar=float(f["n_bar"]), n_dropped_slow=int(f["n_dropped_slow"]), masked=masked,
        )


def run_all_observers(
    cfg: EstimatorChoicesConfig,
    inputs: StudyInputs,
    paths: PathsConfig | None = None,
    population: HaloPopulation | None = None,
) -> list[ObserverRun]:
    """Every observer of the lattice; the first `n_masked_observers` with Section 2.

    The population is loaded only if some observer is not cached yet.

    Returns
    -------
    list of ObserverRun, one per observer
    """
    paths = paths or PathsConfig()
    runs = []
    for i in range(cfg.observers.shape[0]):
        masked = i < cfg.n_masked_observers
        if population is None and not _cache_path(cfg, inputs, i, masked, paths).exists():
            population = load_population(cfg, paths)
        runs.append(run_observer(cfg, population, inputs, i, masked=masked, paths=paths))
        print(f"observer {i}: {runs[-1].radius.size} centers"
              f"{' (+ selected-sky passes)' if masked else ''}")
    return runs


# ---------------------------------------------------------------------------
# Recombination primitives (pure)
# ---------------------------------------------------------------------------


def velocity_sigma(radius: np.ndarray, fraction: float, a_h: float) -> np.ndarray:
    """sigma_u = fraction * aH * R, km/s: a fractional distance error as a velocity error.

    Parameters
    ----------
    radius : ndarray, shape (N,), h^-1 Mpc
    fraction : float
    a_h : float
        km/s per h^-1 Mpc (`scale_factor_hubble(cosmology, 0)` = 100).

    Returns
    -------
    ndarray, shape (N,)
    """
    return fraction * a_h * np.asarray(radius, dtype=float)


def fkp_weights(sigma: np.ndarray, sigma_v: float) -> np.ndarray:
    """w = 1 / (sigma^2 + sigma_v^2); sigma_v = inf gives w = 1 exactly.

    Parameters
    ----------
    sigma : ndarray, shape (N,), km/s
    sigma_v : float, km/s, > 0 or inf

    Returns
    -------
    ndarray, shape (N,)
    """
    sigma = np.asarray(sigma, dtype=float)
    if np.isinf(sigma_v):
        return np.ones_like(sigma)
    return 1.0 / (sigma**2 + sigma_v**2)


@dataclass(frozen=True)
class StackedCurves:
    """Dipole and monopole together (hard rule 6), any leading shape.

    Attributes
    ----------
    dipole : ndarray, shape (..., B)
        Normalized zeta_hat_1, km/s.
    monopole : ndarray, shape (..., B)
        sum w |u_obs| N / sum w / expected: near <|u|>(1 + xi), km/s.
    """

    dipole: np.ndarray
    monopole: np.ndarray


def weighted_stack(
    los_amplitude: np.ndarray,
    count: np.ndarray,
    u_obs: np.ndarray,
    weights: np.ndarray,
    shell_edges: np.ndarray,
    n_bar: float,
) -> StackedCurves:
    """The weighted eq. 24 stack on a complete field (uniform expected count).

    zeta_b = sum_alpha w u_obs a_alpha,b / sum w * `shell_dipole_norm_scale`;
    at w = 1, u_obs = u it equals `normalize_stacked_dipole`'s zeta_hat.

    Parameters
    ----------
    los_amplitude, count : ndarray, shape (N_c, B)
    u_obs : ndarray, shape (N_c,) or (D, N_c)
        Observed velocities; a leading axis of D noise draws is carried through.
    weights : ndarray, shape (N_c,)
    shell_edges : ndarray, shape (B + 1,)
    n_bar : float

    Returns
    -------
    StackedCurves, arrays (B,) or (D, B)
    """
    w = np.asarray(weights, dtype=float)
    u_obs = np.asarray(u_obs, dtype=float)
    total = w.sum()
    if total == 0.0:     # no center selected: NaN, never a zero curve
        nan = np.full(u_obs.shape[:-1] + (los_amplitude.shape[1],), np.nan)
        return StackedCurves(dipole=nan, monopole=nan.copy())
    dipole = ((u_obs * w) @ los_amplitude) / total * shell_dipole_norm_scale(shell_edges, n_bar)
    monopole = ((np.abs(u_obs) * w) @ count) / total / expected_shell_occupancy(n_bar, shell_edges)
    return StackedCurves(dipole=dipole, monopole=monopole)


def masked_stack(
    data_los: np.ndarray,
    data_count: np.ndarray,
    random_los: np.ndarray,
    alpha_r: np.ndarray,
    expected_count: np.ndarray,
    u_obs: np.ndarray,
    weights: np.ndarray,
    *,
    mode: str,
    random_correction: bool = True,
) -> StackedCurves:
    """The weighted masked-sky stack (roadmap Stage 5), in both normalizations.

    With E_alpha,b the expected count (`expected_count`) and
    X_alpha,b = a^D_alpha,b - alpha_R a^R_alpha,b (or a^D alone without the
    random correction):

    - per center: zeta_b = sum_alpha w u X/E / sum_{alpha: E > 0} w / Y10
    - ratio of sums: zeta_b = sum_alpha w u X / sum_alpha w E / Y10

    Both reduce to `weighted_stack` when E = nbar V_b for every center and the
    random amplitude vanishes (the full-sky uniform limit). A center with
    E_alpha,b = 0 has no expected neighbor in that shell and is left out of
    that shell under the per-center mode.

    E is an argument, not built here, because where it comes from matters
    for the per-center mode: E = alpha_R N^R from a finite random catalog
    makes X/E a ratio with a Poisson denominator, biased high where N^R is
    a few (measured in the review of this module: +26% at 0.5 expected
    data neighbors, +4% at 5). The study uses the quadrature E
    (`MaskedPass.expected_count`) and shows the random-count one as a
    separate variant.

    Parameters
    ----------
    data_los, data_count, random_los : ndarray, shape (N_c, B)
    alpha_r : ndarray, shape (N_c,)
    expected_count : ndarray, shape (N_c, B)
    u_obs : ndarray, shape (N_c,) or (D, N_c)
    weights : ndarray, shape (N_c,)
    mode : {"per_center", "ratio_of_sums"}
    random_correction : bool

    Returns
    -------
    StackedCurves, arrays (B,) or (D, B)
    """
    if mode not in VALID_MODES:
        raise ValueError(f"masked_stack: mode must be one of {VALID_MODES}, got {mode!r}.")
    w = np.asarray(weights, dtype=float)
    u_obs = np.asarray(u_obs, dtype=float)
    a_r = np.asarray(alpha_r, dtype=float)[:, None]
    expected = np.asarray(expected_count, dtype=float)
    numerator = data_los - a_r * random_los if random_correction else np.asarray(data_los, float)
    y10 = _y10_norm()
    # A shell where no center expects a neighbor (or an empty center set) is
    # 0/0 by construction: it comes out NaN, a gap on the figures, on purpose.
    with np.errstate(invalid="ignore", divide="ignore"):
        return _masked_curves(u_obs, w, numerator, expected, data_count, y10, mode)


def _masked_curves(u_obs, w, numerator, expected, data_count, y10, mode) -> StackedCurves:
    if mode == MODE_RATIO_OF_SUMS:
        denom = w @ expected
        dipole = ((u_obs * w) @ numerator) / denom / y10
        monopole = ((np.abs(u_obs) * w) @ data_count) / denom
    else:
        has = expected > 0.0
        safe = np.where(has, expected, 1.0)
        denom = w @ has.astype(float)
        dipole = ((u_obs * w) @ np.where(has, numerator / safe, 0.0)) / denom / y10
        monopole = ((np.abs(u_obs) * w) @ np.where(has, data_count / safe, 0.0)) / denom
    return StackedCurves(dipole=dipole, monopole=monopole)


def amplitude_fit(
    curves: np.ndarray,
    template: np.ndarray,
    fit_mask: np.ndarray,
    sigma: np.ndarray | None = None,
) -> np.ndarray:
    """Least-squares amplitude A of `template` in each curve, over `fit_mask`.

    A = sum t c / sigma^2 / sum t^2 / sigma^2 over the fitted shells; with the
    mock-mean truth as template, A = 1 is unbiased and std(A) is the
    fractional error on the dipole amplitude (on f sigma_8 at fixed bias).

    Parameters
    ----------
    curves : ndarray, shape (..., B)
    template : ndarray, shape (B,)
    fit_mask : ndarray, shape (B,), bool
    sigma : ndarray, shape (B,), optional
        Per-shell error; uniform when omitted.

    Returns
    -------
    ndarray, shape (...)
    """
    t = np.asarray(template, dtype=float)[fit_mask]
    c = np.asarray(curves, dtype=float)[..., fit_mask]
    inv_var = np.ones_like(t) if sigma is None else 1.0 / np.asarray(sigma, float)[fit_mask] ** 2
    return (c @ (t * inv_var)) / np.sum(t * t * inv_var)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """The value below which half the total weight lies.

    Parameters
    ----------
    values, weights : ndarray, shape (N,)

    Returns
    -------
    float
    """
    if np.size(values) == 0:
        return float("nan")
    order = np.argsort(values)
    cumulative = np.cumsum(np.asarray(weights, float)[order])
    return float(np.asarray(values, float)[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def effective_number(weights: np.ndarray) -> float:
    """N_eff = (sum w)^2 / sum w^2 (NaN for an empty set)."""
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        return float("nan")
    return float(w.sum() ** 2 / np.sum(w * w))


# ---------------------------------------------------------------------------
# Section 1 and 3: options evaluated on every mock
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StackOption:
    """One (weighting, depth) choice.

    Attributes
    ----------
    label : str
    sigma_v : float
        FKP-like weight parameter, km/s; `SIGMA_V_UNIFORM` (inf) is w = 1.
    radius_range : tuple of float
        Centers with lo <= R < hi, h^-1 Mpc.
    """

    label: str
    sigma_v: float = SIGMA_V_UNIFORM
    radius_range: tuple[float, float] = (0.0, np.inf)


@dataclass(frozen=True)
class OptionCurves:
    """An option on every mock, with and without noise.

    Attributes
    ----------
    option : StackOption
    noisy : StackedCurves
        Arrays (M, D, B): M mocks, D noise draws (the same draws for every
        option).
    noise_free : StackedCurves
        Arrays (M, B): true u, same weights.
    n_centers, median_radius, n_eff : ndarray, shape (M,)
        Per mock: centers used, weighted median R, effective number.
    """

    option: StackOption
    noisy: StackedCurves
    noise_free: StackedCurves
    n_centers: np.ndarray
    median_radius: np.ndarray
    n_eff: np.ndarray


def evaluate_options(
    cfg: EstimatorChoicesConfig,
    runs: list[ObserverRun],
    options: list[StackOption],
    cosmology: CosmologyConfig | None = None,
) -> dict[str, OptionCurves]:
    """Every option on every (observer, region) mock, with paired noise draws.

    The noise of a mock is drawn once (seed `noise_seed` with the observer
    and region) for all its centers, and every option uses those same draws,
    so the differences between options are not noise in the noise.

    Returns
    -------
    dict label -> OptionCurves, in the order of `options`
    """
    cosmology = cosmology or CosmologyConfig()
    a_h = scale_factor_hubble(cosmology, 0.0)
    n_regions = cfg.regions.n_regions
    acc: dict[str, dict[str, list]] = {
        o.label: {k: [] for k in ("nd", "nm", "fd", "fm", "n", "med", "neff")} for o in options
    }
    for i, run in enumerate(runs):
        sigma_all = velocity_sigma(run.radius, cfg.distance_error_fraction, a_h)
        for k in range(n_regions):
            in_k = run.region == k
            z = _rng(cfg.noise_seed, i, k).standard_normal((cfg.n_noise_draws, int(in_k.sum())))
            for o in options:
                lo, hi = o.radius_range
                sel_k = (run.radius[in_k] >= lo) & (run.radius[in_k] < hi)
                rows = np.flatnonzero(in_k)[sel_k]
                sigma = sigma_all[rows]
                w = fkp_weights(sigma, o.sigma_v)
                u_obs = run.u[rows] + sigma * z[:, sel_k]
                args = (run.los_amplitude[rows], run.count[rows])
                noisy = weighted_stack(*args, u_obs, w, run.shell_edges, run.n_bar)
                free = weighted_stack(*args, run.u[rows], w, run.shell_edges, run.n_bar)
                a = acc[o.label]
                a["nd"].append(noisy.dipole)
                a["nm"].append(noisy.monopole)
                a["fd"].append(free.dipole)
                a["fm"].append(free.monopole)
                a["n"].append(rows.size)
                a["med"].append(weighted_median(run.radius[rows], w))
                a["neff"].append(effective_number(w))
    return {
        o.label: OptionCurves(
            option=o,
            noisy=StackedCurves(np.array(acc[o.label]["nd"]), np.array(acc[o.label]["nm"])),
            noise_free=StackedCurves(np.array(acc[o.label]["fd"]), np.array(acc[o.label]["fm"])),
            n_centers=np.array(acc[o.label]["n"]),
            median_radius=np.array(acc[o.label]["med"]),
            n_eff=np.array(acc[o.label]["neff"]),
        )
        for o in options
    }


def weight_options(cfg: EstimatorChoicesConfig) -> list[StackOption]:
    """Section 1: w = 1, inverse variance (sigma_v = sigma_*), the FKP-like scan."""
    out = [StackOption("w = 1"), StackOption("inverse variance", cfg.shells.sigma_star)]
    out += [StackOption(f"FKP sigma_v = {s:g}", s) for s in cfg.sigma_v_grid]
    return out


def depth_options(
    cfg: EstimatorChoicesConfig, inputs: StudyInputs, sigma_v: float = SIGMA_V_UNIFORM, tag: str = "w = 1"
) -> list[StackOption]:
    """Section 3: differential depth shells and cumulative cuts, at one weight."""
    cz = cfg.depth_cz_edges
    r = inputs.depth_radius_edges
    out = []
    for i in range(len(cz) - 1):
        out.append(StackOption(f"{tag}, cz {cz[i]:,.0f}-{cz[i + 1]:,.0f}", sigma_v, (r[i], r[i + 1])))
    for i in range(1, len(cz) - 1):
        out.append(StackOption(f"{tag}, cz < {cz[i]:,.0f}", sigma_v, (0.0, r[i])))
    out.append(StackOption(f"{tag}, no cut", sigma_v))
    return out


@dataclass(frozen=True)
class AmplitudeSummary:
    """The decision numbers of one option.

    Attributes
    ----------
    mean : float
        <A> over mocks and noise draws; 1 is unbiased against the template.
    total_sigma : float
        std of A over mocks and noise draws: the total error.
    noise_sigma : float
        sqrt(mean over mocks of the variance over noise draws).
    signal_sigma : float
        std over mocks of the noise-free A: cosmic variance plus shot noise
        plus center sampling (underestimated: the mocks overlap).
    noise_free_mean : float
        <A> of the noise-free curves.
    """

    mean: float
    total_sigma: float
    noise_sigma: float
    signal_sigma: float
    noise_free_mean: float


def truth_template(truth: OptionCurves) -> np.ndarray:
    """(B,) mock-mean noise-free dipole of the truth option: the fit template."""
    return truth.noise_free.dipole.mean(axis=0)


def summarize_amplitude(
    curves: OptionCurves, template: np.ndarray, fit_mask: np.ndarray
) -> AmplitudeSummary:
    """Fit the template to every mock and draw; reduce to `AmplitudeSummary`.

    The per-shell fit weights are the option's own total scatter, so each
    option is fitted as well as it can be.
    """
    noisy = curves.noisy.dipole
    sigma_b = noisy.reshape(-1, noisy.shape[-1]).std(axis=0, ddof=1)
    a_noisy = amplitude_fit(noisy, template, fit_mask, sigma_b)              # (M, D)
    a_free = amplitude_fit(curves.noise_free.dipole, template, fit_mask, sigma_b)  # (M,)
    return AmplitudeSummary(
        mean=float(a_noisy.mean()),
        total_sigma=float(a_noisy.std(ddof=1)),
        noise_sigma=float(np.sqrt(a_noisy.var(axis=1, ddof=1).mean())),
        signal_sigma=float(a_free.std(ddof=1)),
        noise_free_mean=float(a_free.mean()),
    )


def summary_table(
    results: dict[str, OptionCurves], template: np.ndarray, fit_mask: np.ndarray
):
    """pandas.DataFrame of `AmplitudeSummary` plus centers, median R and N_eff per option."""
    import pandas as pd

    rows = {}
    for label, c in results.items():
        s = summarize_amplitude(c, template, fit_mask)
        rows[label] = {
            "<A> vs w=1 truth": s.mean, "sigma(A) total": s.total_sigma, "noise": s.noise_sigma,
            "cosmic+shot": s.signal_sigma, "<A> noise-free vs w=1 truth": s.noise_free_mean,
            "centers/mock": float(c.n_centers.mean()), "weighted median R": float(c.median_radius.mean()),
            "N_eff/mock": float(c.n_eff.mean()),
        }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Section 2: normalizations on the selected sky
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizationCurves:
    """One normalization on every masked mock, with true u.

    Attributes
    ----------
    label : str
    all, interior, edge : StackedCurves
        Arrays (M_masked, B): all centers, those whose r_max sphere is fully
        inside the survey, and those touching an edge.
    effective_radius : ndarray, shape (M_masked, B)
        Per shell, the weighted median R of the centers under this mode's
        effective weight (w for per center, w E_alpha,b for the ratio of sums).
    """

    label: str
    all: StackedCurves
    interior: StackedCurves
    edge: StackedCurves
    effective_radius: np.ndarray


def evaluate_normalizations(
    cfg: EstimatorChoicesConfig,
    runs: list[ObserverRun],
    sigma_v: float = SIGMA_V_UNIFORM,
    cosmology: CosmologyConfig | None = None,
) -> dict[str, NormalizationCurves]:
    """Truth, per center and ratio of sums (each with and without the random
    correction, E from quadrature), and per center with E from the randoms,
    on the masked mocks, at weight `sigma_v`, with true u.

    The truth is the SAME centers against the complete tracer field: the
    answer the selected-sky estimator should reproduce. Two truths, because
    the two modes weight centers differently: per center gives each center
    w, the ratio of sums gives it w E_alpha,b in shell b. `LABEL_TRUTH`
    is the w-weighted one (the per-center mode's target), `LABEL_TRUTH_WE`
    the w E-weighted one (the ratio of sums' target). Scoring the ratio of
    sums against `LABEL_TRUTH` would charge it for its reweighting as if
    that were normalization error.

    Returns
    -------
    dict label -> NormalizationCurves; "truth (complete field)" first
    """
    cosmology = cosmology or CosmologyConfig()
    a_h = scale_factor_hubble(cosmology, 0.0)
    # (label, mode, random correction, where E comes from)
    variants = [(LABEL_TRUTH, None, True, None), (LABEL_TRUTH_WE, None, True, "quadrature")]
    for mode, name in ((MODE_PER_CENTER, "per center"), (MODE_RATIO_OF_SUMS, "ratio of sums")):
        variants.append((name, mode, True, "quadrature"))
        variants.append((f"{name}, no random correction", mode, False, "quadrature"))
    variants.append((LABEL_PER_CENTER_RANDOM_E, MODE_PER_CENTER, True, "randoms"))
    acc = {v[0]: {k: [] for k in ("a", "i", "e", "r")} for v in variants}

    for run in runs:
        m = run.masked
        if m is None:
            continue
        w_all = fkp_weights(velocity_sigma(run.radius, cfg.distance_error_fraction, a_h), sigma_v)
        e_sources = {"quadrature": m.expected_count, "randoms": m.alpha_r[:, None] * m.random_count}
        for k in range(cfg.regions.n_regions):
            in_k = np.flatnonzero(run.region == k)
            interior = m.completeness[in_k] >= 1.0
            for label, mode, corr, source in variants:
                for key, rows in (("a", in_k), ("i", in_k[interior]), ("e", in_k[~interior])):
                    if mode is None and source is None:
                        curve = weighted_stack(
                            run.los_amplitude[rows], run.count[rows], run.u[rows], w_all[rows],
                            run.shell_edges, run.n_bar,
                        )
                    elif mode is None:
                        curve = _complete_field_shell_weighted(
                            run, rows, w_all[rows][:, None] * e_sources[source][rows],
                        )
                    else:
                        curve = masked_stack(
                            m.data_los[rows], m.data_count[rows], m.random_los[rows],
                            m.alpha_r[rows], e_sources[source][rows], run.u[rows], w_all[rows],
                            mode=mode, random_correction=corr,
                        )
                    acc[label][key].append(curve)
                # The effective weight each center carries in each shell.
                if mode is None and source is None:
                    eff = np.ones((in_k.size, run.shell_edges.size - 1))
                elif mode is None:
                    eff = e_sources[source][in_k]
                elif mode == MODE_RATIO_OF_SUMS:
                    eff = e_sources[source][in_k]
                else:
                    eff = (e_sources[source][in_k] > 0.0).astype(float)
                acc[label]["r"].append([
                    weighted_median(run.radius[in_k], w_all[in_k] * eff[:, b]) if eff[:, b].sum() > 0
                    else np.nan
                    for b in range(eff.shape[1])
                ])

    def _stack(items: list[StackedCurves]) -> StackedCurves:
        return StackedCurves(np.array([c.dipole for c in items]), np.array([c.monopole for c in items]))

    return {
        label: NormalizationCurves(
            label=label, all=_stack(acc[label]["a"]), interior=_stack(acc[label]["i"]),
            edge=_stack(acc[label]["e"]), effective_radius=np.array(acc[label]["r"]),
        )
        for label, *_ in variants
    }


def _complete_field_shell_weighted(
    run: ObserverRun, rows: np.ndarray, shell_weights: np.ndarray
) -> StackedCurves:
    """`weighted_stack` on the complete field with a weight per center AND shell.

    shell_weights : (N_rows, B). Same normalization as `weighted_stack`;
    equal to it when every column is the same vector.
    """
    u = run.u[rows]
    with np.errstate(invalid="ignore", divide="ignore"):
        total = shell_weights.sum(axis=0)
        dipole = (u[:, None] * shell_weights * run.los_amplitude[rows]).sum(axis=0) / total
        monopole = (np.abs(u)[:, None] * shell_weights * run.count[rows]).sum(axis=0) / total
    return StackedCurves(
        dipole=dipole * shell_dipole_norm_scale(run.shell_edges, run.n_bar),
        monopole=monopole / expected_shell_occupancy(run.n_bar, run.shell_edges),
    )


#: The truth each normalization mode is scored against.
_MODE_TRUTH = {"per center": LABEL_TRUTH, "ratio of sums": LABEL_TRUTH_WE}


def matching_truth(label: str) -> str:
    """The truth label a normalization variant is scored against."""
    return next((t for m, t in _MODE_TRUTH.items() if label.startswith(m)), label)


def normalization_amplitude_table(
    results: dict[str, NormalizationCurves], template: np.ndarray, fit_mask: np.ndarray
):
    """pandas.DataFrame: per variant, the fitted amplitude A over the masked
    mocks -- its mean, its own scatter (the total error that variant would
    have), and the scatter and mean of A minus the matching truth (the error
    the normalization itself adds: per-center variants against
    `LABEL_TRUTH`, ratio-of-sums variants against `LABEL_TRUTH_WE`)."""
    import pandas as pd

    amp = {label: amplitude_fit(c.all.dipole, template, fit_mask) for label, c in results.items()}
    rows = {}
    for label, a in amp.items():
        ref_label = matching_truth(label)
        diff = a - amp[ref_label]
        rows[label] = {
            "<A>": float(np.mean(a)), "std(A) total": float(np.std(a, ddof=1)),
            "scored against": ref_label,
            "<A - A_truth>": float(np.mean(diff)), "std(A - A_truth)": float(np.std(diff, ddof=1)),
        }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

#: Okabe-Ito, colorblind-safe; cycled over series.
PALETTE = ("#000000", "#E69F00", "#56B4E9", "#009E73", "#D55E00", "#0072B2", "#CC79A7", "#F0E442")
_BAND_ALPHA = 0.18
#: Fractional padding of a focused y-range (`shell_series_figure(ylim_shells=...)`).
_YLIM_PAD = 0.1
_FIGSIZE = (8.0, 5.0)
#: Size of one panel of `shell_series_panels` relative to `_FIGSIZE`.
_PANEL_SCALE = 0.75
_ZERO_LINE = dict(color="0.5", linewidth=0.8)


@dataclass(frozen=True)
class Series:
    """One curve of a shell figure.

    Attributes
    ----------
    label : str
    values : ndarray, shape (B,)
    lower, upper : ndarray, shape (B,), optional
        Band limits.
    color : str
    linestyle, marker : str
    """

    label: str
    values: np.ndarray
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    color: str = PALETTE[0]
    linestyle: str = "-"
    marker: str = "o"


def mock_band(curves: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and mean -/+ 1 std over every leading axis of (..., B).

    Returns
    -------
    mean, lower, upper : ndarray, shape (B,)
    """
    flat = np.asarray(curves, dtype=float).reshape(-1, np.shape(curves)[-1])
    mean, std = np.nanmean(flat, axis=0), np.nanstd(flat, axis=0, ddof=1)
    return mean, mean - std, mean + std


def shell_series_figure(
    shell_edges: np.ndarray,
    series: list[Series],
    *,
    ylabel: str,
    title: str,
    binned: bool = False,
    ylim_shells: np.ndarray | None = None,
) -> plt.Figure:
    """One statistic against r, a series per curve (hard rules 6 and 10).

    `binned=False` is the line view through r_eff; `binned=True` its lookup
    companion, both through `shell_plotting`. The x-axis always starts at
    r = 0. `ylim_shells` (bool, shape (B,)) sets the y-range from those shells'
    values and bands only, so the noisy innermost shells do not flatten the
    rest; any point left off scale is flagged on the axes, never dropped.
    """
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    _draw_series_axis(ax, shell_edges, series, binned=binned)
    if ylim_shells is not None:
        mask = np.asarray(ylim_shells, dtype=bool)
        lo, hi = _focus_limits(series, mask)
        ax.set_ylim(lo, hi)
        _flag_off_scale(ax, series, lo, hi, shell_edges[:-1][mask][0])
    ax.set_xlabel(r"$r$  [$h^{-1}$ Mpc]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize="small")
    fig.tight_layout()
    return fig


def shell_series_panels(
    shell_edges: np.ndarray,
    panels: list[tuple[str, list[Series]]],
    *,
    ylabel: str,
    title: str,
    binned: bool = False,
    ylim_shells: np.ndarray | None = None,
    n_cols: int = 2,
) -> plt.Figure:
    """`shell_series_figure` split into one panel per group of series, shared axes.

    Every panel is drawn exactly as `shell_series_figure` draws its single
    axis, and all panels share x and y, so curves in different panels are
    compared on one scale. With `ylim_shells`, the shared y-range is set from
    those shells across every panel; each panel flags its own off-scale points.

    Parameters
    ----------
    panels : list of (panel title, list of Series)
    n_cols : int
        Panels per row; rows follow from len(panels).
    """
    n_rows = -(-len(panels) // n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols, sharex=True, sharey=True, squeeze=False,
        figsize=(_FIGSIZE[0] * n_cols * _PANEL_SCALE, _FIGSIZE[1] * n_rows * _PANEL_SCALE),
    )
    flat = axes.ravel()
    for ax, (panel_title, series) in zip(flat, panels):
        _draw_series_axis(ax, shell_edges, series, binned=binned)
        ax.set_title(panel_title, fontsize="medium")
        ax.legend(fontsize="x-small")
    for ax in flat[len(panels):]:
        ax.set_visible(False)
    if ylim_shells is not None:
        mask = np.asarray(ylim_shells, dtype=bool)
        lo, hi = _focus_limits([s for _, series in panels for s in series], mask)
        flat[0].set_ylim(lo, hi)
        for ax, (_, series) in zip(flat, panels):
            _flag_off_scale(ax, series, lo, hi, shell_edges[:-1][mask][0])
    for ax in axes[-1]:
        ax.set_xlabel(r"$r$  [$h^{-1}$ Mpc]")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def _draw_series_axis(ax: plt.Axes, shell_edges: np.ndarray, series: list[Series], *, binned: bool) -> None:
    ax.axhline(0.0, **_ZERO_LINE)
    for s in series:
        band = s.lower is not None and s.upper is not None
        draw_shell_series(
            ax, shell_edges, s.values, binned=binned,
            lower=s.lower if band else None, upper=s.upper if band else None,
            color=s.color, marker=s.marker, linestyle=s.linestyle, label=s.label,
            band_alpha=_BAND_ALPHA if band else None,
        )
    finish_shell_axis(ax, shell_edges, binned=binned)


def _series_arrays(series: list[Series]) -> list[np.ndarray]:
    return [np.asarray(a, float) for s in series for a in (s.values, s.lower, s.upper) if a is not None]


def _focus_limits(series: list[Series], mask: np.ndarray) -> tuple[float, float]:
    """Padded (lo, hi) of the masked shells' values and bands, zero included."""
    focus = np.concatenate([a[mask] for a in _series_arrays(series)] + [np.zeros(1)])
    focus = focus[np.isfinite(focus)]
    lo, hi = focus.min(), focus.max()
    pad = _YLIM_PAD * (hi - lo if hi > lo else 1.0)
    return lo - pad, hi + pad


def _flag_off_scale(ax: plt.Axes, series: list[Series], lo: float, hi: float, r_from: float) -> None:
    every = np.concatenate(_series_arrays(series))
    every = every[np.isfinite(every)]
    if np.any((every < lo) | (every > hi)):
        ax.text(0.01, 0.01, f"y-range set by shells from r = {r_from:.1f}; inner points off scale",
                transform=ax.transAxes, fontsize="x-small", color="0.35")


def option_series(
    results: dict[str, OptionCurves],
    labels: list[str],
    *,
    statistic: str = "dipole",
    noise_free_labels: tuple[str, ...] = (),
    dashed_noise_free: tuple[str, ...] = (),
) -> list[Series]:
    """Mock mean with the total 1-sigma band for each named option.

    Options in `noise_free_labels` are drawn from their noise-free curves
    (the truth); those in `dashed_noise_free` get an extra dashed noise-free
    curve without a band.
    """
    out = []
    for i, label in enumerate(labels):
        c = results[label]
        color = PALETTE[i % len(PALETTE)]
        if label in noise_free_labels:
            mean, lo, hi = mock_band(getattr(c.noise_free, statistic))
            out.append(Series(f"{label} (true u)", mean, lo, hi, color))
            continue
        mean, lo, hi = mock_band(getattr(c.noisy, statistic))
        out.append(Series(label, mean, lo, hi, color))
        if label in dashed_noise_free:
            free = getattr(c.noise_free, statistic).mean(axis=0)
            out.append(Series(f"{label}, true u", free, color=color, linestyle="--", marker="s"))
    return out


def scatter_series(results: dict[str, OptionCurves], labels: list[str]) -> list[Series]:
    """Per-shell 1-sigma of the dipole: total (solid) and noise only (dashed)."""
    out = []
    for i, label in enumerate(labels):
        d = results[label].noisy.dipole
        total = d.reshape(-1, d.shape[-1]).std(axis=0, ddof=1)
        noise = np.sqrt(d.var(axis=1, ddof=1).mean(axis=0))
        color = PALETTE[i % len(PALETTE)]
        out.append(Series(f"{label}: total", total, color=color))
        out.append(Series(f"{label}: noise only", noise, color=color, linestyle="--", marker="s"))
    return out


def reweighting_shift_series(
    results: dict[str, OptionCurves], reference: str, labels: list[str]
) -> list[Series]:
    """zeta(w, true u) - zeta(reference, true u), mock mean and 1 std."""
    ref = results[reference].noise_free.dipole
    out = []
    for i, label in enumerate(labels):
        mean, lo, hi = mock_band(results[label].noise_free.dipole - ref)
        out.append(Series(label, mean, lo, hi, PALETTE[(i + 1) % len(PALETTE)]))
    return out


def sigma_v_figure(
    sigma_v: np.ndarray, values: np.ndarray, *, ylabel: str, title: str,
    endpoints: dict[str, float], reference: float | None = None,
) -> plt.Figure:
    """A summary number against sigma_v (log axis), endpoints as labelled lines."""
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    ax.plot(sigma_v, values, marker="o", color=PALETTE[5], label="FKP-like, w = 1/(sigma_u^2 + sigma_v^2)")
    for i, (name, value) in enumerate(endpoints.items()):
        ax.axhline(value, color=PALETTE[(i + 1) % len(PALETTE)], linestyle="--", label=name)
    if reference is not None:
        ax.axhline(reference, **_ZERO_LINE)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\sigma_v$  [km/s]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize="small")
    fig.tight_layout()
    return fig


def error_budget_figure(table, labels: list[str], *, title: str) -> plt.Figure:
    """Stacked variance bars, noise against cosmic+shot, per option.

    `table` is a `summary_table` result; bar heights are variances (they add),
    and the label on top is the total sigma(A).
    """
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    x = np.arange(len(labels))
    noise = table.loc[labels, "noise"].to_numpy() ** 2
    signal = table.loc[labels, "cosmic+shot"].to_numpy() ** 2
    ax.bar(x, signal, color=PALETTE[2], label="cosmic + shot (true u)")
    ax.bar(x, noise, bottom=signal, color=PALETTE[1], label="velocity noise")
    for xi, total in zip(x, table.loc[labels, "sigma(A) total"].to_numpy()):
        ax.annotate(f"{total:.3f}", (xi, 0), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize="small")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel(r"variance of the fitted amplitude $A$")
    ax.set_title(title)
    ax.legend(fontsize="small")
    fig.tight_layout()
    return fig


def radial_target_figure(inputs: StudyInputs, runs: list[ObserverRun], regions: SkyRegions) -> plt.Figure:
    """The mock centers' n(R) per region against the real T target."""
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    edges = inputs.radial_edges
    mid = 0.5 * (edges[1:] + edges[:-1])
    ax.plot(mid, inputs.center_target_counts, color=PALETTE[0], marker="o", label="target (real T, per region)")
    drawn = np.array([
        np.histogram(r.radius[r.region == k], bins=edges)[0] for r in runs for k in range(regions.n_regions)
    ])
    mean, lo, hi = mock_band(drawn)
    ax.plot(mid, mean, color=PALETTE[1], marker="s", linestyle="--", label="mock mean")
    ax.fill_between(mid, lo, hi, color=PALETTE[1], alpha=_BAND_ALPHA)
    ax.set_xlim(left=0.0)
    ax.set_xlabel(r"$R$  [$h^{-1}$ Mpc]")
    ax.set_ylabel(f"centers per {inputs.radial_edges[1] - inputs.radial_edges[0]:g} $h^{{-1}}$ Mpc")
    ax.set_title("CF4-like centers: mocks against the real T sample")
    ax.legend(fontsize="small")
    fig.tight_layout()
    return fig


def normalization_series(
    results: dict[str, NormalizationCurves],
    labels: list[str],
    *,
    subset: str = "all",
    statistic: str = "dipole",
    relative_to_truth: bool = True,
) -> list[Series]:
    """Mock mean and 1 std of each normalization, optionally minus its
    matching truth (`matching_truth`)."""
    out = []
    for i, label in enumerate(labels):
        values = getattr(getattr(results[label], subset), statistic)
        if relative_to_truth:
            values = values - getattr(getattr(results[matching_truth(label)], subset), statistic)
        mean, lo, hi = mock_band(values)
        out.append(Series(label, mean, lo, hi, PALETTE[i % len(PALETTE)],
                          linestyle="--" if "no random" in label else "-"))
    return out


def normalization_scatter_series(
    results: dict[str, NormalizationCurves], labels: list[str], *, subset: str = "all"
) -> list[Series]:
    """Per-shell std across masked mocks of (normalization - matching truth):
    the error the normalization itself adds, with the truth's own scatter removed."""
    out = []
    for i, label in enumerate(labels):
        diff = getattr(results[label], subset).dipole - getattr(results[matching_truth(label)], subset).dipole
        out.append(Series(label, np.nanstd(diff, axis=0, ddof=1), color=PALETTE[i % len(PALETTE)],
                          linestyle="--" if "no random" in label else "-"))
    return out


def shell_radii(shell_edges: np.ndarray) -> np.ndarray:
    """r_eff per shell (re-exported for the notebook's tables)."""
    return volume_weighted_shell_radii(shell_edges)
