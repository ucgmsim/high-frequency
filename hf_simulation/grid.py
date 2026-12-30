"""Rays through a 3-D model of the ground.

`GridMedium` is a `Medium`, so it can take the place of the 1-D `Layers`. It holds the
ground on a grid, and finds each ray by bending. No ray goes below its source. The ground
just under a station matters more and changes faster, so each station also has a `Column`
of its own, for the site gain.

The caller makes the grid. Depths are below the ground, as in the 1-D model, so the ground
is flat here. See PHYSICS.md, section 8.
"""

import dataclasses
import functools

import numpy as np
import pyproj
from numpy.typing import ArrayLike

from hf_simulation._checks import _checked, _checked_knots
from hf_simulation.medium import Rays, Station, _quarter_wavelength_gain
from hf_simulation.sources import Sources
from hf_simulation.types import Floats, Grid, GridIndices, Matrix, Vector

NODES = 80
"""Points along a ray, its ends included.

On 200 m columns of the New Zealand model, 40 nodes double the largest 1% of the errors in
travel time. More than 80 do not help: they follow each cell more closely, so there are
more ways for a ray to stop before it is the quickest."""
SAMPLES = 4
"""Points at which the sums along the finished ray are taken between two nodes.

With 32, travel time changes by less than 0.03%, and t* by less than 0.3%."""
BOW = 0.2
"""Sag of the arc that a ray starts from, over its range.

Bending finds the quickest ray near its start. A straight start stays in the slow ground of
a basin: 10% of the rays then take over 16% longer than the quickest. The error is smallest
from 0.2 to 0.25."""
MAX_ITERATIONS = 30
BLOCK = 100
"""Sources traced at once, with two rays each. Many more do not fit in a core's cache."""
TOLERANCE_S = 0.005
"""A ray has settled when a step shortens its travel time by less than this."""
WORKING = np.float32
"""Type of a ray's coordinates, which start near the station. This is a millimetre at 10 km,
and the arithmetic is a third faster than in double precision."""


@dataclasses.dataclass(frozen=True)
class Column:
    """The ground under a station.

    Parameters
    ----------
    depth_km : Vector
        Depth of each level, from zero down.
    slowness_s_km : Vector
        One over the shear-wave speed at each level.
    density_g_cm3 : Vector
        Density at each level.
    """

    depth_km: Vector
    slowness_s_km: Vector
    density_g_cm3: Vector

    def __post_init__(self) -> None:
        """Make sure that the levels and values are correct."""
        depth = _checked_knots("depth_km", self.depth_km, count=2)
        object.__setattr__(self, "depth_km", depth)
        for name in ("slowness_s_km", "density_g_cm3"):
            value = _checked(name, getattr(self, name), above=0.0)
            if value.shape != depth.shape:
                raise ValueError("Column needs one value of each property per level")
            object.__setattr__(self, name, value)

    def sums(self) -> tuple[Vector, Vector]:
        """Sum time, and density over time, from the surface to each level.

        Returns
        -------
        time_s : Vector
            Shear-wave travel time to each level.
        mass : Vector
            Integral of density over that time.
        """
        time = np.diff(self.depth_km) * _middles(self.slowness_s_km)
        mass = time * _middles(self.density_g_cm3)
        return np.append(0.0, np.cumsum(time)), np.append(0.0, np.cumsum(mass))

    @property
    def vs30(self) -> float:
        """float: Time-averaged shear-wave speed of the top 30 m, in m/s."""
        if self.depth_km[-1] < 0.03:
            raise ValueError("Vs30 needs a column of at least 30 m")
        time, _ = self.sums()
        return float(30.0 / np.interp(0.03, self.depth_km, time))


@dataclasses.dataclass(frozen=True)
class GridMedium:
    """A 3-D model of the ground, linear between the points of a grid.

    Beyond its edges, the model continues with the values at the edge. Average the ground
    onto the levels with `level_weights`, and do not read it at the levels alone.

    The three grids can be larger than one process should hold, so nothing here copies them
    or reads them from end to end. They can be single precision, read-only, memory-mapped
    or in shared memory. Thus their values have no check until a ray crosses them. They
    must be finite and more than zero.

    Parameters
    ----------
    crs : pyproj.CRS
        The projected CRS of the grid, in metres.
    corner_km : tuple of float
        Easting and northing of the first column.
    step_km : float
        Distance between columns, the same both ways.
    depth_km : Vector
        Depth of each level below the ground, from zero down. The spacing can vary.
    slowness_s_km : Grid
        One over the shear-wave speed, (easting, northing, depth), in C order.
    density_g_cm3 : Grid
        Density, with the same shape and order.
    qs : Grid
        Shear-wave quality factor Q0, in Q(f) = Q0 f^x, with the same shape and order.
    columns : dict
        The `Column` under each station, by its longitude and latitude.
    """

    crs: pyproj.CRS
    corner_km: tuple[float, float]
    step_km: float
    depth_km: Vector
    slowness_s_km: Grid
    density_g_cm3: Grid
    qs: Grid
    columns: dict[tuple[float, float], Column]

    def __post_init__(self) -> None:
        """Make sure that the grid is correct, except for the values in it."""
        units = {axis.unit_name for axis in self.crs.axis_info}
        if not self.crs.is_projected or units != {"metre"}:
            raise ValueError(
                f"crs must be projected and in metres, got {self.crs.name}"
            )
        # Python's floats, because numpy's would make single precision double.
        east, north = map(float, _checked("corner_km", self.corner_km))
        object.__setattr__(self, "corner_km", (east, north))
        step = float(_checked("step_km", self.step_km, above=0.0))
        object.__setattr__(self, "step_km", step)
        _checked_knots("depth_km", self.depth_km, count=2)
        for name in ("slowness_s_km", "density_g_cm3", "qs"):
            grid = getattr(self, name)
            if grid.shape != self.slowness_s_km.shape:
                raise ValueError(
                    f"{name} has shape {grid.shape}, but slowness_s_km has shape"
                    f" {self.slowness_s_km.shape}"
                )
            if not grid.flags.c_contiguous:
                raise ValueError(
                    f"{name} must be contiguous and in C order, or each query would copy"
                    " it. Use np.ascontiguousarray once, before the workers start"
                )
        *across, levels = self.slowness_s_km.shape
        if len(across) != 2 or min(across) < 2 or levels != len(self.depth_km):
            raise ValueError(
                f"The grids have shape {self.slowness_s_km.shape}, but must have at"
                f" least two columns each way and {len(self.depth_km)} levels"
            )

    def properties_at(self, sources: Sources) -> tuple[Vector, Vector]:
        """Find the shear-wave speed and density at each source.

        Parameters
        ----------
        sources : Sources
            The rupture.

        Returns
        -------
        vs_km_s : Vector
            Shear-wave speed at each source.
        density_g_cm3 : Vector
            Density at each source.
        """
        points = self._points(
            sources.longitude_deg, sources.latitude_deg, sources.depth_km
        )
        slowness, density = self._read(points, self.slowness_s_km, self.density_g_cm3)
        return 1.0 / slowness.astype(float), density.astype(float)

    def trace(self, sources: Sources, station: Station) -> Rays:
        """Find a ray of least travel time from each source to the station.

        Each ray stays above its source, as the direct ray does.

        Parameters
        ----------
        sources : Sources
            The rupture.
        station : Station
            The station.

        Returns
        -------
        Rays
            One ray for each source.

        Raises
        ------
        ValueError
            If a ray crosses a slowness or Q that is not finite and more than zero.
        """
        starts = self._points(
            sources.longitude_deg, sources.latitude_deg, sources.depth_km
        )
        end = self._points(station.longitude_deg, station.latitude_deg, 0.0)
        blocks = range(0, starts.shape[1], BLOCK)
        length, time, t_star, *leaving = np.concatenate(
            [self._follow(starts[:, i : i + BLOCK], end) for i in blocks], axis=1
        )
        sums = np.stack([time, t_star])
        if not np.all(np.isfinite(sums) & (sums >= 0.0)) or np.any(time == 0.0):
            raise ValueError(
                "A ray crosses slowness or qs that is not finite and more than zero"
            )
        east, north, down = leaving
        # Grid north is not true north. This is the angle between them at each source.
        factors = _projection(self.crs.srs).get_factors(
            sources.longitude_deg, sources.latitude_deg
        )
        return Rays(
            length_km=length,
            time_s=time,
            t_star_s=t_star,
            azimuth_rad=np.arctan2(east, north)
            + np.radians(factors.meridian_convergence),
            takeoff_rad=np.arctan2(np.hypot(east, north), down),
        )

    def site_gain(
        self,
        sources: Sources,
        station: Station,
        frequency_hz: Vector,
    ) -> Matrix:
        """Calculate the quarter-wavelength gain of the ground beneath the station.

        As in `hf_simulation.Layers`, the material at the source has no lower limit.

        Parameters
        ----------
        sources : Sources
            The rupture.
        station : Station
            The station, one of those with a column.
        frequency_hz : Vector
            Frequencies, more than zero.

        Returns
        -------
        Matrix
            Gain in amplitude, (source, frequency).

        Raises
        ------
        ValueError
            If the station has no column, or its column ends above a source.
        """
        place = station.longitude_deg, station.latitude_deg
        if place not in self.columns:
            raise ValueError(f"There is no column under the station at {place}")
        column = self.columns[place]
        if sources.depth_km.max() > column.depth_km[-1]:
            raise ValueError(
                f"The column at {place} ends at {column.depth_km[-1]:g} km, above a source"
            )
        return _quarter_wavelength_gain(
            frequency_hz,
            column.depth_km,
            *column.sums(),
            sources.depth_km,
            *self.properties_at(sources),
        )

    def _points(
        self, longitude_deg: ArrayLike, latitude_deg: ArrayLike, depth_km: ArrayLike
    ) -> Floats:
        """Project to (easting, northing, depth), in km from the first column."""
        to_grid = _transformer(self.crs.srs)
        east, north = to_grid.transform(longitude_deg, latitude_deg)
        columns = np.broadcast_arrays(
            np.divide(east, 1e3), np.divide(north, 1e3), depth_km
        )
        points = np.stack(columns).reshape(3, -1)
        points[:2] -= np.array(self.corner_km)[:, None]
        return points

    def _cells(
        self, points: Floats, origin: tuple[int, int]
    ) -> tuple[GridIndices, list[Floats], Floats]:
        """Find each point's cell: its corners' indices, the place in it, its height.

        The points are (easting, northing, depth) from the column `origin`, and the place
        is from 0 to 1 along each. The first three axes of the indices are the corners.
        """
        nx, ny, nz = self.slowness_s_km.shape
        east, north, depth = points
        # Count columns from the origin, so that where the grid starts changes only whole
        # numbers and never the round-off.
        west, south = origin
        x = np.clip(east / self.step_km, -west, nx - 1.0 - west)
        y = np.clip(north / self.step_km, -south, ny - 1.0 - south)
        # `fmin` gives a real column to a point that bad ground has sent to NaN. Its place
        # stays NaN, so `trace` still finds it.
        i = np.fmin(np.floor(x), nx - 2.0 - west)
        j = np.fmin(np.floor(y), ny - 2.0 - south)
        levels = np.asarray(self.depth_km, points.dtype)
        k = np.searchsorted(levels[1:-1], depth, side="right")
        height = np.diff(levels)[k]
        z = np.clip((depth - levels[k]) / height, 0.0, 1.0)
        # Indices of 64 bits, because the grids can have more than 2^31 points.
        column = (i.astype(np.int64) + west) * ny + j.astype(np.int64) + south
        first = column * nz + k
        corner = np.arange(2)
        steps = (corner[:, None, None] * ny + corner[:, None]) * nz + corner
        return np.add.outer(steps, first), [x - i, y - j, z], height

    def _read(
        self,
        points: Floats,
        *grids: Grid,
        origin: tuple[int, int] = (0, 0),
    ) -> list[Floats]:
        """Interpolate each grid at the points."""
        corners, place, _ = self._cells(points, origin)
        read = []
        for grid in grids:
            values = _take(grid, corners)
            for along in place:
                values = values[0] + along * (values[1] - values[0])
            read.append(values)
        return read

    def _slowness_and_gradient(
        self, points: Floats, floor: Floats, origin: tuple[int, int]
    ) -> tuple[Floats, Floats]:
        """Interpolate the slowness at the points, with its gradient there.

        The values at each ray's `floor` continue down from it, (source, 1).
        """
        east, north, depth = points
        corners, (x, y, z), height = self._cells(
            np.stack([east, north, np.minimum(depth, floor)]), origin
        )
        values = _take(self.slowness_s_km, corners)
        east = values[1] - values[0]
        values = values[0] + x * east
        east = east[0] + y * (east[1] - east[0])
        north = values[1] - values[0]
        values = values[0] + y * north
        down = values[1] - values[0]
        gradient = [
            (east[0] + z * (east[1] - east[0])) / self.step_km,
            (north[0] + z * (north[1] - north[0])) / self.step_km,
            np.where(depth < floor, down / height, 0.0),
        ]
        return values[0] + z * down, np.stack(gradient)

    def _follow(self, starts: Floats, end: Floats) -> Floats:
        """Bend rays, and sum along them.

        The rows are length, travel time, t*, and the ray's direction at the source as
        easting, northing, depth.
        """
        # The column nearest the station. Halves go up, whatever the column's number.
        nearest = np.floor(end[:2, 0] / self.step_km + 0.5)
        origin = int(nearest[0]), int(nearest[1])
        shift = self.step_km * np.append(nearest, 0.0)[:, None]
        rays = self._bend(
            (starts - shift).astype(WORKING), (end - shift).astype(WORKING), origin
        )
        steps = np.diff(rays)
        length = _norm(steps)
        # The nodes are too far apart to sum over, so sample evenly between them. Take one
        # sample of each step at a time, because all of them do not fit in the cache.
        slowness, loss = np.zeros((2, *length.shape), WORKING)
        for sample in range(SAMPLES):
            points = rays[..., :-1] + steps * ((sample + 0.5) / SAMPLES)
            read, qs = self._read(points, self.slowness_s_km, self.qs, origin=origin)
            slowness += read / SAMPLES
            loss += read / qs / SAMPLES
        # A step's direction is the ray's at its middle, so continue the turn from the
        # second step to the first back to the source.
        first, second = np.moveaxis(steps[..., :2] / length[:, :2], -1, 0)
        back = length[:, 0] / (length[:, 0] + length[:, 1])
        east, north, down = first + back * (first - second)
        return np.stack(
            [
                length.sum(1),
                (length * slowness).sum(1),
                (length * loss).sum(1),
                east,
                north,
                np.minimum(down, 0.0),  # no ray leaves downwards
            ]
        ).astype(float)

    def _bend(self, starts: Floats, end: Floats, origin: tuple[int, int]) -> Floats:
        """Bend arcs into rays, (axis, source, node), by Fermat's principle.

        The travel time of a chain of nodes acts like the energy of a stretched string,
        whose tension is the slowness. Each step goes to where the string would rest if
        the tension and the pull of the slowness gradient stayed as they are. That can
        overshoot, so a ray keeps a step only if it is quicker, and else tries half of it.

        Nothing has to keep a ray in the ground. The surface values continue upwards, so
        the path at the surface under any path above it is shorter and just as fast.

        The values at the source continue downwards in the same way, so a ray gains nothing
        below its source. Without this floor, the quickest ray to a far station is a head
        wave along the Moho. That is weak, but `simulate` would give it the amplitude of a
        direct ray. `Layers` has the same floor, because its rays only go up.
        """
        # Close together near the station, where the speed changes most.
        left = np.linspace(1.0, 0.0, NODES, dtype=WORKING) ** 2
        arc = end[..., None] + (starts - end)[..., None] * left
        range_km = np.hypot(*(starts - end)[:2])
        # The slowness gradient stops at the floor, and a ray can stick there. So bend a
        # second one, which starts along the floor and climbs near the station, as a far
        # direct ray does. Few sources stick both, so keep the quicker.
        low = arc.copy()
        # Straight for a source under the station, where the nodes would meet.
        drop = np.minimum(range_km, starts[2])
        low[2] += drop[:, None] * (1.0 - (1.0 - left) ** 6 - left)
        arc[2] += BOW * range_km[:, None] * 4.0 * left * (1.0 - left)
        rays = np.concatenate([arc, low], axis=1)
        floor = np.tile(starts[2], 2)[:, None]
        time, move = self._time_and_move(rays, floor, origin)
        share = np.ones_like(time)
        bending = np.arange(len(time))
        for _ in range(MAX_ITERATIONS):
            trial = rays[:, bending]
            trial[..., 1:-1] += share[bending, None] * move[:, bending]
            trial_time, trial_move = self._time_and_move(trial, floor[bending], origin)
            saved = time[bending] - trial_time
            quicker = saved > 0.0
            better = bending[quicker]
            rays[:, better] = trial[:, quicker]
            move[:, better] = trial_move[:, quicker]
            time[better] = trial_time[quicker]
            share[better] = np.minimum(2.0 * share[better], 1.0)
            share[bending[~quicker]] /= 2.0
            # Settled if the last step saved little, or if only tiny ones would.
            settled = np.where(quicker, saved < TOLERANCE_S, share[bending] < 0.05)
            bending = bending[~settled]
            if bending.size == 0:
                break
        # What is left below the floor saved nothing, so it can go.
        rays[2] = np.minimum(rays[2], floor)
        arc, low = np.split(rays, 2, axis=1)
        arc_time, low_time = np.split(time, 2)
        return np.where((low_time < arc_time)[:, None], low, arc)

    def _time_and_move(
        self, rays: Floats, floor: Floats, origin: tuple[int, int]
    ) -> tuple[Floats, Floats]:
        """Calculate each ray's travel time, and the step that should shorten it."""
        slowness, gradient = self._slowness_and_gradient(rays, floor, origin)
        steps = np.diff(rays)
        length = _norm(steps)
        middle = _middles(slowness)
        tension = middle / length
        force = np.diff(steps * tension)
        force -= gradient[..., 1:-1] * _middles(length)
        # Only across the ray, or the nodes would slide along it and bunch up.
        along = rays[..., 2:] - rays[..., :-2]
        along /= _norm(along)
        force -= _dot(force, along) * along
        move = _rest(tension, force)
        move -= _dot(move, along) * along
        return (length * middle).sum(-1), move


def level_weights(sample_km: Vector, depth_km: Vector) -> Matrix:
    """Make weights that average samples down a column onto the levels of a grid.

    A value read at the level alone is wrong wherever the ground jumps between levels. This
    average keeps the vertical travel time: the levels, joined by straight lines, have the
    same integral as the samples. Smooth levels also help the rays to bend.

    Average the slowness, and find Q from the average of slowness / Q, because those are
    what the travel time and t* add up.

    Parameters
    ----------
    sample_km : Vector
        Depths of the samples, from zero down. They include every level.
    depth_km : Vector
        Depths of the levels, from zero to the last sample.

    Returns
    -------
    Matrix
        Weights, (level, sample). Each row sums to one.

    Raises
    ------
    ValueError
        If a level is not among the samples.

    Examples
    --------
    >>> import numpy as np
    >>> samples = np.linspace(0.0, 2.0, 21)
    >>> weights = level_weights(samples, np.array([0.0, 1.0, 2.0]))
    >>> slowness = np.where(samples < 1.0, 2.0, 0.5)[None, None]  # (east, north, depth)
    >>> qs = 50.0 / slowness
    >>> level_slowness = slowness @ weights.T
    >>> level_qs = level_slowness / ((slowness / qs) @ weights.T)
    >>> level_slowness.round(3)
    array([[[2.   , 1.175, 0.5  ]]])
    """
    _checked_knots("sample_km", sample_km, count=2)
    _checked_knots("depth_km", depth_km, count=2)
    if not np.isin(depth_km, sample_km).all() or depth_km[-1] != sample_km[-1]:
        raise ValueError(
            "The samples must include every level, and end at the last. Join them with"
            " np.union1d"
        )
    # Each level carries a hat: one at the level, zero at its neighbours. The hats sum to
    # one at each depth, so the integrals over them sum to that over the whole column.
    hats = np.array(
        [np.interp(sample_km, depth_km, hat) for hat in np.eye(len(depth_km))]
    )
    steps = np.diff(sample_km)
    weights = hats * 0.5 * (np.append(steps, 0.0) + np.append(0.0, steps))
    return weights / weights.sum(axis=1, keepdims=True)


@functools.cache
def _transformer(srs: str) -> pyproj.Transformer:
    """Make the conversion from longitude and latitude, which is slow to make."""
    return pyproj.Transformer.from_crs("EPSG:4326", srs, always_xy=True)


@functools.cache
def _projection(srs: str) -> pyproj.Proj:
    """Make the projection, which is slow to make."""
    return pyproj.Proj(srs)


def _take(grid: Grid, indices: GridIndices) -> Floats:
    """Read values at flat indices, in the grid's memory and not from a copy."""
    return np.asarray(grid).reshape(-1).take(indices)


def _dot(a: Floats, b: Floats) -> Floats:
    """Multiply vectors whose components are along the first axis."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(vectors: Floats) -> Floats:
    """Calculate the lengths of vectors whose components are along the first axis."""
    return np.sqrt(_dot(vectors, vectors))


def _middles(values: Floats) -> Floats:
    """Average each pair of neighbours along the last axis."""
    return 0.5 * (values[..., 1:] + values[..., :-1])


def _rest(tension: Floats, force: Floats) -> Floats:
    """Find where strings, held at both ends, come to rest under a force on their nodes.

    The pull in a string, tension times stretch, drops by the force at each node. That
    leaves one unknown, the pull at the start, and the stretches must sum to zero.
    """
    dropped = np.zeros((*force.shape[:-1], tension.shape[-1]), force.dtype)
    np.cumsum(force, axis=-1, out=dropped[..., 1:])
    slack = 1.0 / tension
    start = (dropped * slack).sum(-1) / slack.sum(-1)
    return np.cumsum((start[..., None] - dropped) * slack, axis=-1)[..., :-1]
