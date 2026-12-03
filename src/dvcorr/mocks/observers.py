"""
observers.py
------------
Mock-survey geometry inside a periodic simulation box: where the observers
stand, which part of the sky a mock covers, and how its objects are drawn and
thinned in distance. Pure functions on arrays; every number arrives as an
argument (CLAUDE.md hard rule 4: the caller's config holds them).

Periodicity (hard rule 3)
-------------------------
`periodic_carve` is the one place this module applies the minimum-image
convention, and it is the same contract as
`dvcorr.pipeline.velocity_centered.load_and_carve` (docs/architecture.md, PBC
carving contract): positions come out as the nearest image of the observer,
continuous around it, so everything downstream (the estimators,
`dvcorr.geometry`) works in plain Euclidean geometry. Unlike `load_and_carve`
it accepts any observer, not just the box center, so a sphere may cross the
box faces. The radius may not exceed half the box, beyond which the nearest
image is not unique.

Sky regions
-----------
A mock "cone" is a region of the sky made of whole HEALPix pixels at a coarse
`nside` (NESTED ordering), listed explicitly as pixel groups. `SkyRegions`
checks that the groups partition the sky, have equal areas, and are each
connected through shared pixel EDGES (a corner contact does not count: at
nside = 1 the equatorial pixels 4 and 5 touch only at a vertex). The default
used by the estimator-choice study, ((0, 4), (1, 5), (2, 6), (3, 7), (8, 9),
(10, 11)), gives six contiguous regions of 1/6 of the sky each (the SDSS cap
is about 0.18).

Used by `dvcorr.pipeline.estimator_choices`; written to be reused by Stage 9's
mock observers.
"""

from __future__ import annotations

from dataclasses import dataclass

import healpy as hp
import numpy as np

from dvcorr import conventions
from dvcorr.geometry import unit_vector

#: Rows handled at a time by the chunked loops below (`periodic_carve`,
#: `shell_completeness`). A memory knob only: results do not depend on it.
CHUNK_ROWS: int = 4_000_000


# ---------------------------------------------------------------------------
# Observers and the periodic carve
# ---------------------------------------------------------------------------


def observer_lattice(n_per_axis: int, box_size: float = conventions.BOX_SIZE) -> np.ndarray:
    """Observers on a cubic lattice, one at the center of each sub-cube.

    Parameters
    ----------
    n_per_axis : int
        Lattice points per axis, >= 1. 1 gives the box center
        (`conventions.OBSERVER_POSITION` for MDPL2); 2 gives the eight points
        (L/4, 3L/4)^3.
    box_size : float
        Side of the periodic box, h^-1 Mpc.

    Returns
    -------
    ndarray, shape (n_per_axis**3, 3)
        Observer positions in [0, box_size), x varying slowest.
    """
    if n_per_axis < 1:
        raise ValueError(f"observer_lattice: n_per_axis must be >= 1, got {n_per_axis}.")
    # (k + 1/2) L / n: the center of the k-th sub-cube along each axis.
    ticks = (np.arange(n_per_axis) + 0.5) * box_size / n_per_axis
    grid = np.stack(np.meshgrid(ticks, ticks, ticks, indexing="ij"), axis=-1)
    return grid.reshape(-1, 3)


def periodic_carve(
    pos: np.ndarray,
    observer: np.ndarray,
    radius: float,
    box_size: float = conventions.BOX_SIZE,
    chunk_size: int = CHUNK_ROWS,
) -> tuple[np.ndarray, np.ndarray]:
    """The objects within `radius` of `observer`, as minimum images.

    Parameters
    ----------
    pos : ndarray, shape (N, 3)
        Box coordinates, h^-1 Mpc, in [0, box_size).
    observer : ndarray, shape (3,)
        Any point in the box.
    radius : float
        Carve radius, h^-1 Mpc, in (0, box_size / 2].
    box_size : float
        Periodic box side, h^-1 Mpc.
    chunk_size : int
        Rows processed at a time, to bound the temporary memory. A memory
        knob, not a physical choice; the result does not depend on it.

    Returns
    -------
    carved : ndarray, shape (N_in, 3)
        observer + minimum-image displacement: continuous around the
        observer, possibly outside [0, box_size). Euclidean distances among
        these rows are the periodic ones.
    index : ndarray, shape (N_in,), int
        Rows of `pos` that were kept, in increasing order, so any per-object
        array can be carved the same way.
    """
    if not (0.0 < radius <= box_size / 2.0):
        raise ValueError(
            f"periodic_carve: radius must be in (0, box_size/2 = {box_size / 2.0}], "
            f"got {radius}; beyond half the box the nearest image is not unique."
        )
    pos = np.asarray(pos, dtype=float)
    observer = np.asarray(observer, dtype=float)
    kept_rows: list[np.ndarray] = []
    kept_disp: list[np.ndarray] = []
    for start in range(0, pos.shape[0], chunk_size):
        d = pos[start:start + chunk_size] - observer
        d -= box_size * np.round(d / box_size)          # minimum image (rule 3)
        inside = np.einsum("ij,ij->i", d, d) <= radius * radius
        kept_rows.append(np.flatnonzero(inside) + start)
        kept_disp.append(d[inside])
    index = np.concatenate(kept_rows) if kept_rows else np.zeros(0, dtype=int)
    disp = np.concatenate(kept_disp) if kept_disp else np.zeros((0, 3))
    return observer + disp, index


# ---------------------------------------------------------------------------
# Sky regions
# ---------------------------------------------------------------------------


def _edge_neighbours(nside: int, pixel: int) -> set[int]:
    """NESTED pixels sharing an edge with `pixel` (healpy's SW, NW, NE, SE)."""
    around = hp.get_all_neighbours(nside, pixel, nest=True)
    return {int(around[i]) for i in (0, 2, 4, 6) if around[i] >= 0}


@dataclass(frozen=True)
class SkyRegions:
    """A partition of the sky into equal-area, contiguous regions of HEALPix pixels.

    Attributes
    ----------
    nside : int
        HEALPix resolution of the pixels (NESTED ordering).
    pixel_groups : tuple of tuple of int
        The pixels of each region. Must cover every pixel exactly once, all
        groups the same size, each group connected through shared edges.
    """

    nside: int
    pixel_groups: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        n_pix = hp.nside2npix(self.nside)
        flat = sorted(p for g in self.pixel_groups for p in g)
        if flat != list(range(n_pix)):
            raise ValueError(f"SkyRegions: pixel_groups must partition the {n_pix} pixels.")
        if len({len(g) for g in self.pixel_groups}) != 1:
            raise ValueError("SkyRegions: every region must have the same number of pixels.")
        for group in self.pixel_groups:
            reached, frontier = {group[0]}, [group[0]]
            while frontier:
                for q in _edge_neighbours(self.nside, frontier.pop()) & set(group):
                    if q not in reached:
                        reached.add(q)
                        frontier.append(q)
            if reached != set(group):
                raise ValueError(f"SkyRegions: region {group} is not connected through pixel edges.")

    @property
    def n_regions(self) -> int:
        return len(self.pixel_groups)

    @property
    def sky_fraction(self) -> float:
        """Fraction of the full sky covered by one region."""
        return 1.0 / self.n_regions

    @property
    def region_of_pixel(self) -> np.ndarray:
        """(12 nside^2,) int: the region of each NESTED pixel."""
        table = np.empty(hp.nside2npix(self.nside), dtype=int)
        for k, group in enumerate(self.pixel_groups):
            table[list(group)] = k
        return table


def sky_region_index(directions: np.ndarray, regions: SkyRegions) -> np.ndarray:
    """Which region each direction falls in.

    Parameters
    ----------
    directions : ndarray, shape (N, 3)
        Vectors from the observer (need not be unit length; zero rows are
        not allowed).
    regions : SkyRegions

    Returns
    -------
    ndarray, shape (N,), int
        Region index in [0, regions.n_regions).
    """
    d = np.atleast_2d(np.asarray(directions, dtype=float))
    pix = hp.vec2pix(regions.nside, d[:, 0], d[:, 1], d[:, 2], nest=True)
    return regions.region_of_pixel[pix]


# ---------------------------------------------------------------------------
# Radial distributions: matched draws, thinning, randoms
# ---------------------------------------------------------------------------


def shell_volume_fraction_counts(
    radius: np.ndarray, radial_edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Counts per radial bin and each bin's volume r_hi^3 - r_lo^3.

    The two pieces of a number density n(R) up to the common factor
    (4 pi / 3) * sky fraction, which cancels in every relative use below.

    Parameters
    ----------
    radius : ndarray, shape (N,)
    radial_edges : ndarray, shape (K + 1,), strictly increasing

    Returns
    -------
    counts : ndarray, shape (K,), float
    volume : ndarray, shape (K,)
    """
    edges = np.asarray(radial_edges, dtype=float)
    counts, _ = np.histogram(np.asarray(radius, dtype=float), bins=edges)
    return counts.astype(float), edges[1:] ** 3 - edges[:-1] ** 3


def relative_radial_selection(radius: np.ndarray, radial_edges: np.ndarray) -> np.ndarray:
    """The shape of a sample's number density in distance, peak = 1.

    phi_k = n_k / max(n), with n_k the count in bin k over the bin's volume.
    Used as a keep-probability: thinning a uniform field with it reproduces
    the sample's radial density *shape* (not its normalization).

    Parameters
    ----------
    radius : ndarray, shape (N,)
    radial_edges : ndarray, shape (K + 1,)

    Returns
    -------
    ndarray, shape (K,), in [0, 1]
    """
    counts, volume = shell_volume_fraction_counts(radius, radial_edges)
    density = counts / volume
    peak = density.max()
    if peak <= 0.0:
        raise ValueError("relative_radial_selection: no object falls in the radial bins.")
    return density / peak


def draw_radially_matched(
    radius: np.ndarray,
    target_counts: np.ndarray,
    radial_edges: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a subset whose histogram in distance matches a target.

    In each bin, `min(target, available)` objects are drawn without
    replacement. A bin with fewer objects than its target is kept whole and
    the deficit reported, never filled by drawing twice.

    Parameters
    ----------
    radius : ndarray, shape (N,)
        Distance of each candidate from the observer.
    target_counts : ndarray, shape (K,)
        Wanted count per bin (rounded to the nearest integer).
    radial_edges : ndarray, shape (K + 1,)
    rng : numpy.random.Generator

    Returns
    -------
    index : ndarray, shape (N_drawn,), int
        Rows of `radius` drawn, in increasing order.
    shortfall : ndarray, shape (K,), int
        target - drawn per bin (0 where the target was met).
    """
    edges = np.asarray(radial_edges, dtype=float)
    target = np.rint(np.asarray(target_counts, dtype=float)).astype(int)
    if target.shape != (edges.size - 1,):
        raise ValueError("draw_radially_matched: target_counts must have one entry per bin.")
    bin_of = np.digitize(np.asarray(radius, dtype=float), edges) - 1
    drawn: list[np.ndarray] = []
    shortfall = np.zeros(target.size, dtype=int)
    for k, want in enumerate(target):
        available = np.flatnonzero(bin_of == k)
        take = min(want, available.size)
        shortfall[k] = want - take
        if take > 0:
            drawn.append(rng.choice(available, size=take, replace=False))
    index = np.sort(np.concatenate(drawn)) if drawn else np.zeros(0, dtype=int)
    return index, shortfall


def thin_by_radial_selection(
    radius: np.ndarray,
    keep_probability: np.ndarray,
    radial_edges: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Random thinning with a keep-probability that depends on distance.

    Objects outside the radial edges are dropped (probability 0): the outer
    edge is the survey's depth limit.

    Parameters
    ----------
    radius : ndarray, shape (N,)
    keep_probability : ndarray, shape (K,), in [0, 1]
    radial_edges : ndarray, shape (K + 1,)
    rng : numpy.random.Generator

    Returns
    -------
    ndarray, shape (N,), bool
        True for objects kept.
    """
    p_bins = np.asarray(keep_probability, dtype=float)
    edges = np.asarray(radial_edges, dtype=float)
    bin_of = np.digitize(np.asarray(radius, dtype=float), edges) - 1
    inside = (bin_of >= 0) & (bin_of < p_bins.size)
    p = np.zeros(bin_of.size)
    p[inside] = p_bins[bin_of[inside]]
    return rng.random(bin_of.size) < p


def radial_selection_randoms(
    n_points: int,
    keep_probability: np.ndarray,
    radial_edges: np.ndarray,
    observer: np.ndarray,
    regions: SkyRegions,
    region: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Unclustered points with the density shape `keep_probability` in one region.

    The exact expectation of `thin_by_radial_selection` applied to a uniform
    field, restricted to one sky region: the radius is drawn bin by bin with
    probability proportional to phi_k (r_hi^3 - r_lo^3), uniformly in r^3
    within the bin; the direction is isotropic, kept only inside `region`
    (rejection).

    Parameters
    ----------
    n_points : int
        Number of randoms returned.
    keep_probability : ndarray, shape (K,)
    radial_edges : ndarray, shape (K + 1,)
    observer : ndarray, shape (3,)
    regions : SkyRegions
    region : int
    rng : numpy.random.Generator

    Returns
    -------
    ndarray, shape (n_points, 3)
        Positions, h^-1 Mpc, in the observer's continuous frame.
    """
    edges = np.asarray(radial_edges, dtype=float)
    phi = np.asarray(keep_probability, dtype=float)
    cube_lo, cube_hi = edges[:-1] ** 3, edges[1:] ** 3
    mass = phi * (cube_hi - cube_lo)
    which = rng.choice(phi.size, size=n_points, p=mass / mass.sum())
    r = np.cbrt(cube_lo[which] + rng.random(n_points) * (cube_hi[which] - cube_lo[which]))

    directions = np.zeros((0, 3))
    while directions.shape[0] < n_points:
        # Oversample by the number of regions: about one batch suffices.
        trial = unit_vector(rng.normal(size=((n_points - directions.shape[0]) * regions.n_regions, 3)))
        keep = sky_region_index(trial, regions) == region
        directions = np.vstack([directions, trial[keep]])
    return np.asarray(observer, dtype=float) + r[:, None] * directions[:n_points]


def fibonacci_sphere(n_points: int) -> np.ndarray:
    """Nearly uniform unit vectors on the sphere (golden-angle spiral).

    Parameters
    ----------
    n_points : int

    Returns
    -------
    ndarray, shape (n_points, 3)
    """
    k = np.arange(n_points) + 0.5
    cos_theta = 1.0 - 2.0 * k / n_points
    sin_theta = np.sqrt(1.0 - cos_theta**2)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    phi = golden_angle * k
    return np.stack([sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta], axis=1)


def shell_completeness(
    centers: np.ndarray,
    observer: np.ndarray,
    shell_radius: float,
    max_radius: float,
    regions: SkyRegions,
    region: int,
    n_directions: int,
) -> np.ndarray:
    """Fraction of a sphere of radius `shell_radius` around each center that
    lies inside the survey (the region, within `max_radius` of the observer).

    1 means the center's outermost shell is complete; below 1 it touches the
    survey's radial or angular edge.

    Parameters
    ----------
    centers : ndarray, shape (N, 3)
    observer : ndarray, shape (3,)
    shell_radius : float
    max_radius : float
        The survey's depth limit.
    regions : SkyRegions
    region : int
    n_directions : int
        Points on the sphere (`fibonacci_sphere`); sets the resolution.

    Returns
    -------
    ndarray, shape (N,), in [0, 1]
    """
    directions = fibonacci_sphere(n_directions)
    rel = np.atleast_2d(np.asarray(centers, dtype=float)) - np.asarray(observer, dtype=float)
    out = np.empty(rel.shape[0])
    per_chunk = max(1, CHUNK_ROWS // n_directions)
    for start in range(0, rel.shape[0], per_chunk):
        p = rel[start:start + per_chunk, None, :] + shell_radius * directions[None, :, :]
        flat = p.reshape(-1, 3)
        inside = (np.linalg.norm(flat, axis=1) < max_radius) & (
            sky_region_index(flat, regions) == region
        )
        out[start:start + per_chunk] = inside.reshape(p.shape[:2]).mean(axis=1)
    return out


def selected_volume(
    keep_probability: np.ndarray, radial_edges: np.ndarray, regions: SkyRegions
) -> float:
    """Integral of phi over one region out to the survey depth, (h^-1 Mpc)^3.

    Exact for a region of whole pixels: sky_fraction * (4 pi / 3) *
    sum_k phi_k (r_hi^3 - r_lo^3).

    Returns
    -------
    float
    """
    edges = np.asarray(radial_edges, dtype=float)
    cubes = edges[1:] ** 3 - edges[:-1] ** 3
    # 4 pi / 3: the volume of the unit ball, part of the shell-volume formula.
    return float(regions.sky_fraction * 4.0 * np.pi / 3.0 * np.sum(np.asarray(keep_probability) * cubes))


def selected_shell_volume(
    centers: np.ndarray,
    observer: np.ndarray,
    shell_edges: np.ndarray,
    keep_probability: np.ndarray,
    radial_edges: np.ndarray,
    regions: SkyRegions,
    region: int,
    n_directions: int,
    n_radii: int,
) -> np.ndarray:
    """Integral of phi(R) * [inside the region] over each shell around each center.

    Multiplied by N_data / `selected_volume` this is the EXPECTED number of
    selected tracers in the shell: the per-center normalization of the
    masked estimator without the Poisson noise of a finite random catalog
    (a small-count denominator would bias a per-center ratio).

    Quadrature: in every shell, `n_radii` radii stratified uniformly in r^3
    times the `n_directions` points of `fibonacci_sphere`, each point
    carrying V_b / (n_radii * n_directions). The same deterministic point set
    is used for every center.

    Parameters
    ----------
    centers : ndarray, shape (N_c, 3)
    observer : ndarray, shape (3,)
    shell_edges : ndarray, shape (B + 1,)
    keep_probability : ndarray, shape (K,)
    radial_edges : ndarray, shape (K + 1,)
        phi is 0 beyond the last edge (the survey depth).
    regions : SkyRegions
    region : int
    n_directions, n_radii : int

    Returns
    -------
    ndarray, shape (N_c, B), (h^-1 Mpc)^3
    """
    shell_edges = np.asarray(shell_edges, dtype=float)
    phi = np.asarray(keep_probability, dtype=float)
    r_edges = np.asarray(radial_edges, dtype=float)
    directions = fibonacci_sphere(n_directions)
    lo3, hi3 = shell_edges[:-1] ** 3, shell_edges[1:] ** 3
    frac = (np.arange(n_radii) + 0.5) / n_radii
    radii = np.cbrt(lo3[:, None] + frac[None, :] * (hi3 - lo3)[:, None])          # (B, n_radii)
    offsets = radii[:, :, None, None] * directions[None, None, :, :]              # (B, n_r, n_d, 3)
    offsets = offsets.reshape(shell_edges.size - 1, -1, 3)                        # (B, K, 3)
    n_b, n_k = offsets.shape[:2]
    # 4 pi / 3: unit-ball volume in V_b = (4 pi / 3)(hi^3 - lo^3).
    shell_volume = 4.0 * np.pi / 3.0 * (hi3 - lo3)

    rel = np.atleast_2d(np.asarray(centers, dtype=float)) - np.asarray(observer, dtype=float)
    out = np.empty((rel.shape[0], n_b))
    per_chunk = max(1, CHUNK_ROWS // (n_b * n_k))
    for start in range(0, rel.shape[0], per_chunk):
        p = rel[start:start + per_chunk, None, None, :] + offsets[None]           # (n, B, K, 3)
        flat = p.reshape(-1, 3)
        r = np.linalg.norm(flat, axis=1)
        bin_of = np.digitize(r, r_edges) - 1
        inside_depth = (bin_of >= 0) & (bin_of < phi.size)
        value = np.zeros(r.size)
        value[inside_depth] = phi[bin_of[inside_depth]]
        nonzero = value > 0.0
        value[nonzero] *= sky_region_index(flat[nonzero], regions) == region
        out[start:start + per_chunk] = value.reshape(p.shape[:3]).mean(axis=2) * shell_volume
    return out
