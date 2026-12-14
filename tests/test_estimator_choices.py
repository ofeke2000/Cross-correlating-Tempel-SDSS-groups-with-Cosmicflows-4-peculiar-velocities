"""
test_estimator_choices.py
-------------------------
Tests for `dvcorr.pipeline.estimator_choices` (the weights / normalization /
depth recombinations) and `dvcorr.mocks.observers` (mock geometry).

The load-bearing ones:
- the recombination at w = 1 and true u IS `normalize_stacked_dipole`'s curve,
  so every option in the study is measured in the same normalization as the
  published box result;
- the infall sign gate survives noise, inverse-variance weights and both
  selected-sky normalizations (hard rule 2: a negative zeta_1 here is a bug);
- both selected-sky normalizations reduce to the uniform stack in the
  full-sky uniform limit.
"""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest

from dvcorr import conventions
from dvcorr.estimators.shell_dipole import (
    expected_shell_occupancy,
    velocity_centered_shell_dipole,
)
from dvcorr.mocks.observers import (
    SkyRegions,
    draw_radially_matched,
    fibonacci_sphere,
    observer_lattice,
    periodic_carve,
    radial_selection_randoms,
    selected_shell_volume,
    selected_volume,
    shell_completeness,
    sky_region_index,
    thin_by_radial_selection,
)
from dvcorr.pipeline.estimator_choices import (
    MODE_PER_CENTER,
    MODE_RATIO_OF_SUMS,
    EstimatorChoicesConfig,
    amplitude_fit,
    effective_number,
    fkp_weights,
    line_of_sight_amplitude,
    masked_stack,
    velocity_sigma,
    weighted_median,
    weighted_stack,
)
from dvcorr.pipeline.velocity_centered import normalize_stacked_dipole
from tests.test_geometry import R_SHELL
from tests.test_velocity_centered_dipole import _VC_SUB_VOLUME_RADIUS, _joint_gate_toy

_EDGES = np.array([0.0, 5.0, 10.0, 20.0])
_REGIONS = SkyRegions(1, ((0, 4), (1, 5), (2, 6), (3, 7), (8, 9), (10, 11)))


def _random_run(seed: int = 0):
    """A small clustered-free box run: centers and tracers uniform near the observer."""
    rng = np.random.default_rng(seed)
    observer = conventions.OBSERVER_POSITION
    tracers = observer + rng.uniform(-60.0, 60.0, size=(4000, 3))
    centers = observer + rng.uniform(-30.0, 30.0, size=(200, 3))
    velocities = rng.normal(0.0, 300.0, size=(200, 3))
    result = velocity_centered_shell_dipole(
        centers, velocities, tracers, _EDGES, sub_volume_radius=100.0, observer=observer
    )
    return result, tracers.shape[0] / 120.0**3


# ---------------------------------------------------------------------------
# The recombination is the published normalization
# ---------------------------------------------------------------------------


def test_line_of_sight_amplitude_times_u_is_the_estimator_numerator():
    result, _ = _random_run()
    los = line_of_sight_amplitude(result.per_center_amplitude, result.per_center_u)
    np.testing.assert_allclose(result.per_center_u[:, None] * los, result.per_center_dipole)


def test_weighted_stack_at_unit_weight_and_true_u_is_normalize_stacked_dipole():
    result, n_bar = _random_run()
    los = line_of_sight_amplitude(result.per_center_amplitude, result.per_center_u)
    stack = weighted_stack(
        los, result.per_center_count, result.per_center_u,
        np.ones(result.n_centers), _EDGES, n_bar,
    )
    reference = normalize_stacked_dipole(
        shell_edges=_EDGES, dipole=result.dipole, monopole=result.monopole,
        per_center_dipole=result.per_center_dipole,
        null_dipoles=np.zeros((2, _EDGES.size - 1)), n_centers=result.n_centers, n_bar=n_bar,
    )
    np.testing.assert_allclose(stack.dipole, reference.zeta_hat, rtol=1e-12)
    np.testing.assert_allclose(stack.monopole, reference.monopole_norm, rtol=1e-12)


def test_weighted_stack_is_invariant_to_the_weight_scale_and_carries_noise_draws():
    result, n_bar = _random_run()
    los = line_of_sight_amplitude(result.per_center_amplitude, result.per_center_u)
    w = np.random.default_rng(1).uniform(0.1, 2.0, result.n_centers)
    a = weighted_stack(los, result.per_center_count, result.per_center_u, w, _EDGES, n_bar)
    b = weighted_stack(los, result.per_center_count, result.per_center_u, 7.0 * w, _EDGES, n_bar)
    np.testing.assert_allclose(a.dipole, b.dipole)
    draws = np.stack([result.per_center_u, 2.0 * result.per_center_u])
    c = weighted_stack(los, result.per_center_count, draws, w, _EDGES, n_bar)
    assert c.dipole.shape == (2, _EDGES.size - 1)
    np.testing.assert_allclose(c.dipole[0], a.dipole)
    np.testing.assert_allclose(c.dipole[1], 2.0 * a.dipole)


def test_noise_averages_away():
    """Zero-mean noise on u leaves the stacked dipole unbiased."""
    result, n_bar = _random_run()
    los = line_of_sight_amplitude(result.per_center_amplitude, result.per_center_u)
    w = np.ones(result.n_centers)
    truth = weighted_stack(los, result.per_center_count, result.per_center_u, w, _EDGES, n_bar)
    sigma = np.full(result.n_centers, 2000.0)
    z = np.random.default_rng(2).standard_normal((4000, result.n_centers))
    noisy = weighted_stack(los, result.per_center_count, result.per_center_u + sigma * z, w, _EDGES, n_bar)
    standard_error = noisy.dipole.std(axis=0, ddof=1) / np.sqrt(z.shape[0])
    assert np.all(np.abs(noisy.dipole.mean(axis=0) - truth.dipole) < 5.0 * standard_error)


# ---------------------------------------------------------------------------
# Sign gate under noise, weights and both selected-sky normalizations
# ---------------------------------------------------------------------------


def test_infall_sign_gate_survives_noise_weights_and_both_normalizations():
    centers, velocities, tracers = _joint_gate_toy()
    edges = np.array([0.5 * R_SHELL, 1.5 * R_SHELL])
    result = velocity_centered_shell_dipole(
        centers, velocities, tracers, edges, sub_volume_radius=_VC_SUB_VOLUME_RADIUS
    )
    los = line_of_sight_amplitude(result.per_center_amplitude, result.per_center_u)
    radius = np.linalg.norm(centers - conventions.OBSERVER_POSITION, axis=1)
    sigma = velocity_sigma(radius, 0.01, 100.0)   # small: the toy's infall must dominate
    w = fkp_weights(sigma, 250.0)
    u_obs = result.per_center_u + sigma * np.random.default_rng(3).standard_normal(sigma.size)

    uniform = weighted_stack(los, result.per_center_count, u_obs, w, edges, 1.0)
    assert uniform.dipole[0] > 0.0

    # Selected sky with a flat random field: E = 1 per center, no random dipole.
    ones = np.ones_like(los)
    for mode in (MODE_PER_CENTER, MODE_RATIO_OF_SUMS):
        masked = masked_stack(
            los, result.per_center_count, np.zeros_like(los), np.ones(sigma.size), ones,
            u_obs, w, mode=mode,
        )
        assert masked.dipole[0] > 0.0


# ---------------------------------------------------------------------------
# Selected-sky normalizations
# ---------------------------------------------------------------------------


def test_both_normalizations_reduce_to_the_uniform_stack():
    """E = nbar V_b for every center and no random dipole: the full-sky uniform limit."""
    result, n_bar = _random_run()
    los = line_of_sight_amplitude(result.per_center_amplitude, result.per_center_u)
    w = np.random.default_rng(4).uniform(0.5, 1.5, result.n_centers)
    alpha_r = np.full(result.n_centers, 0.25)
    expected = np.tile(expected_shell_occupancy(n_bar, _EDGES), (result.n_centers, 1))
    uniform = weighted_stack(los, result.per_center_count, result.per_center_u, w, _EDGES, n_bar)
    for mode in (MODE_PER_CENTER, MODE_RATIO_OF_SUMS):
        masked = masked_stack(
            los, result.per_center_count, np.zeros_like(los), alpha_r, expected,
            result.per_center_u, w, mode=mode,
        )
        np.testing.assert_allclose(masked.dipole, uniform.dipole, rtol=1e-12)
        np.testing.assert_allclose(masked.monopole, uniform.monopole, rtol=1e-12)


def test_normalizations_differ_when_expected_counts_differ():
    """Per center weights every center by w; the ratio of sums by w E."""
    los = np.array([[1.0], [3.0]])
    random_count = np.array([[1.0], [3.0]])
    u = np.array([1.0, 1.0])
    kwargs = dict(data_count=random_count, random_los=np.zeros_like(los),
                  alpha_r=np.ones(2), expected_count=random_count, u_obs=u, weights=np.ones(2))
    per_center = masked_stack(los, mode=MODE_PER_CENTER, **kwargs).dipole
    ratio = masked_stack(los, mode=MODE_RATIO_OF_SUMS, **kwargs).dipole
    y10 = np.sqrt(3.0 / (4.0 * np.pi))
    np.testing.assert_allclose(per_center * y10, [1.0])        # (1/1 + 3/3) / 2
    np.testing.assert_allclose(ratio * y10, [1.0])             # (1 + 3) / (1 + 3)
    los2 = np.array([[2.0], [3.0]])
    np.testing.assert_allclose(masked_stack(los2, mode=MODE_PER_CENTER, **kwargs).dipole * y10, [1.5])
    np.testing.assert_allclose(masked_stack(los2, mode=MODE_RATIO_OF_SUMS, **kwargs).dipole * y10, [1.25])


def test_per_center_skips_a_shell_with_no_expected_neighbor():
    los = np.array([[1.0], [5.0]])
    random_count = np.array([[1.0], [0.0]])
    out = masked_stack(los, random_count, np.zeros_like(los), np.ones(2), random_count,
                       np.ones(2), np.ones(2), mode=MODE_PER_CENTER)
    assert np.isfinite(out.dipole[0])
    np.testing.assert_allclose(out.dipole * np.sqrt(3.0 / (4.0 * np.pi)), [1.0])


def test_masked_stack_rejects_an_unknown_mode():
    z = np.zeros((1, 1))
    with pytest.raises(ValueError):
        masked_stack(z, z, z, np.ones(1), z, np.ones(1), np.ones(1), mode="average")


# ---------------------------------------------------------------------------
# Weights and summaries
# ---------------------------------------------------------------------------


def test_fkp_weights_span_inverse_variance_and_unit_weight():
    sigma = np.array([100.0, 1000.0, 5000.0])
    np.testing.assert_array_equal(fkp_weights(sigma, np.inf), np.ones(3))
    np.testing.assert_allclose(fkp_weights(sigma, 250.0), 1.0 / (sigma**2 + 250.0**2))
    np.testing.assert_allclose(velocity_sigma(np.array([10.0]), 0.2, 100.0), [200.0])


def test_amplitude_fit_recovers_a_scaled_template():
    template = np.array([5.0, 4.0, 3.0, 2.0])
    mask = np.array([False, True, True, True])
    curves = np.stack([0.5 * template, 2.0 * template])
    np.testing.assert_allclose(amplitude_fit(curves, template, mask), [0.5, 2.0])
    np.testing.assert_allclose(amplitude_fit(curves, template, mask, np.array([1, 2, 3, 4.0])), [0.5, 2.0])


def test_weighted_median_and_effective_number():
    assert weighted_median(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 10.0])) == 3.0
    assert effective_number(np.ones(10)) == pytest.approx(10.0)
    assert effective_number(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)


def test_config_fit_mask_includes_the_shell_starting_at_eight():
    cfg = EstimatorChoicesConfig()
    inner = cfg.shells.shell_edges[:-1][cfg.fit_mask()]
    assert inner[0] == pytest.approx(cfg.fit_min_radius)
    assert inner.size == 6


# ---------------------------------------------------------------------------
# Mock geometry (dvcorr.mocks.observers)
# ---------------------------------------------------------------------------


def test_observer_lattice():
    obs = observer_lattice(2, 1000.0)
    assert obs.shape == (8, 3)
    assert set(np.unique(obs)) == {250.0, 750.0}


def test_periodic_carve_wraps_across_the_box_face():
    box = 100.0
    pos = np.array([[99.0, 50.0, 50.0], [1.0, 50.0, 50.0], [50.0, 50.0, 50.0]])
    carved, index = periodic_carve(pos, np.array([2.0, 50.0, 50.0]), 10.0, box_size=box)
    np.testing.assert_array_equal(index, [0, 1])
    np.testing.assert_allclose(carved[0], [-1.0, 50.0, 50.0])   # nearest image, not 99
    np.testing.assert_allclose(carved[1], [1.0, 50.0, 50.0])
    with pytest.raises(ValueError):
        periodic_carve(pos, np.zeros(3), 60.0, box_size=box)


def test_periodic_carve_does_not_depend_on_the_chunk_size():
    rng = np.random.default_rng(5)
    pos = rng.uniform(0.0, 100.0, size=(1000, 3))
    a, ia = periodic_carve(pos, np.array([5.0, 95.0, 50.0]), 30.0, box_size=100.0)
    b, ib = periodic_carve(pos, np.array([5.0, 95.0, 50.0]), 30.0, box_size=100.0, chunk_size=7)
    np.testing.assert_array_equal(ia, ib)
    np.testing.assert_allclose(a, b)


def test_sky_regions_partition_the_sky_into_equal_areas():
    regions = _REGIONS
    assert regions.n_regions == 6
    pix_vectors = np.array(hp.pix2vec(64, np.arange(hp.nside2npix(64)), nest=True)).T
    counts = np.bincount(sky_region_index(pix_vectors, regions), minlength=6)
    assert np.all(counts == counts[0])
    with pytest.raises(ValueError):
        SkyRegions(1, ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)))  # 4-5 meet at a vertex only
    with pytest.raises(ValueError):
        SkyRegions(1, ((0, 4), (1, 5)))                                    # not a partition
    with pytest.raises(ValueError):
        SkyRegions(1, ((0, 4, 3), (1, 5), (2, 6), (7,), (8, 9), (10, 11)))  # unequal sizes


def test_draw_radially_matched_hits_the_target_and_reports_the_shortfall():
    rng = np.random.default_rng(6)
    radius = rng.uniform(0.0, 30.0, 3000)
    edges = np.array([0.0, 10.0, 20.0, 30.0])
    available = np.histogram(radius, edges)[0]
    target = np.array([50.0, 100.0, available[2] + 7.0])
    idx, shortfall = draw_radially_matched(radius, target, edges, rng)
    np.testing.assert_array_equal(np.histogram(radius[idx], edges)[0], [50, 100, available[2]])
    np.testing.assert_array_equal(shortfall, [0, 0, 7])
    assert np.unique(idx).size == idx.size


def test_thinning_and_randoms_follow_the_same_selection():
    rng = np.random.default_rng(7)
    edges = np.array([0.0, 50.0, 100.0])
    phi = np.array([1.0, 0.25])
    regions = _REGIONS
    randoms = radial_selection_randoms(20000, phi, edges, np.zeros(3), regions, 3, rng)
    assert np.all(sky_region_index(randoms, regions) == 3)
    r = np.linalg.norm(randoms, axis=1)
    # Mass per bin ~ phi * (r_hi^3 - r_lo^3): 1 * 1 : 0.25 * 7.
    frac_inner = np.mean(r < 50.0)
    assert frac_inner == pytest.approx(1.0 / (1.0 + 0.25 * 7.0), abs=0.015)
    uniform_r = 100.0 * np.cbrt(rng.random(40000))
    keep = thin_by_radial_selection(uniform_r, phi, edges, rng)
    assert np.mean(uniform_r[keep] < 50.0) == pytest.approx(frac_inner, abs=0.015)
    assert not np.any(thin_by_radial_selection(np.array([150.0]), phi, edges, rng))


def test_shell_completeness_interior_and_edge():
    regions = _REGIONS
    direction = fibonacci_sphere(1000)
    region_of = sky_region_index(direction, regions)
    # A direction deep inside region 0: the mean of its members, normalized.
    center_dir = direction[region_of == 0].mean(axis=0)
    center_dir /= np.linalg.norm(center_dir)
    inner = shell_completeness(center_dir[None] * 1000.0, np.zeros(3), 5.0, 2000.0, regions, 0, 200)
    edge = shell_completeness(center_dir[None] * 1998.0, np.zeros(3), 5.0, 2000.0, regions, 0, 200)
    assert inner[0] == 1.0
    assert 0.0 < edge[0] < 1.0


def test_selected_shell_volume_is_the_shell_volume_deep_inside_a_flat_selection():
    direction = fibonacci_sphere(2000)
    center_dir = direction[sky_region_index(direction, _REGIONS) == 0].mean(axis=0)
    center = 150.0 * center_dir / np.linalg.norm(center_dir)
    edges = np.array([0.0, 5.0, 10.0])
    depth = np.array([0.0, 400.0])
    v = selected_shell_volume(center[None], np.zeros(3), edges, np.ones(1), depth, _REGIONS, 0, 64, 4)
    np.testing.assert_allclose(v[0], 4.0 * np.pi / 3.0 * np.diff(edges**3), rtol=1e-12)
    half = selected_shell_volume(center[None], np.zeros(3), edges, np.full(1, 0.5), depth, _REGIONS, 0, 64, 4)
    np.testing.assert_allclose(half, 0.5 * v)
    other = selected_shell_volume(center[None], np.zeros(3), edges, np.ones(1), depth, _REGIONS, 1, 64, 4)
    np.testing.assert_array_equal(other, 0.0)


def test_quadrature_expected_count_matches_the_random_catalog_at_the_edges():
    """N * selected_shell_volume / selected_volume against the realized random counts."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(8)
    edges_r = np.array([0.0, 60.0, 100.0])
    phi = np.array([1.0, 0.4])
    n = 400_000
    randoms = radial_selection_randoms(n, phi, edges_r, np.zeros(3), _REGIONS, 2, rng)
    centers = randoms[rng.choice(n, 40, replace=False)]          # many touch an edge
    shells = np.array([5.0, 15.0])
    expected = n / selected_volume(phi, edges_r, _REGIONS) * selected_shell_volume(
        centers, np.zeros(3), shells, phi, edges_r, _REGIONS, 2, 256, 8
    )
    tree = cKDTree(randoms)
    realized = np.array([len(tree.query_ball_point(c, shells[1])) - len(tree.query_ball_point(c, shells[0]))
                         for c in centers])
    np.testing.assert_allclose(realized.sum(), expected[:, 0].sum(), rtol=0.02)


def test_shell_weighted_truth_reduces_to_weighted_stack_and_truths_match_modes():
    from dvcorr.pipeline import estimator_choices as ec

    result, n_bar = _random_run()
    los = line_of_sight_amplitude(result.per_center_amplitude, result.per_center_u)
    run = ec.ObserverRun(
        observer=conventions.OBSERVER_POSITION, shell_edges=_EDGES, n_bar=n_bar,
        region=np.zeros(result.n_centers, dtype=int), radius=np.ones(result.n_centers),
        u=result.per_center_u, los_amplitude=los, count=result.per_center_count,
        shortfall=np.zeros((1, 1), dtype=int), n_dropped_slow=0, masked=None,
    )
    rows = np.arange(result.n_centers)
    w = np.random.default_rng(9).uniform(0.5, 1.5, result.n_centers)
    shell_w = np.tile(w[:, None], (1, _EDGES.size - 1))
    a = ec._complete_field_shell_weighted(run, rows, shell_w)
    b = weighted_stack(los, result.per_center_count, result.per_center_u, w, _EDGES, n_bar)
    np.testing.assert_allclose(a.dipole, b.dipole, rtol=1e-12)
    np.testing.assert_allclose(a.monopole, b.monopole, rtol=1e-12)

    assert ec.matching_truth("per center") == ec.LABEL_TRUTH
    assert ec.matching_truth("per center, E from randoms") == ec.LABEL_TRUTH
    assert ec.matching_truth("ratio of sums, no random correction") == ec.LABEL_TRUTH_WE
