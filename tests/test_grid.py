"""Why the rays through a `GridMedium` are right.

The argument has six parts, and each uses only what the ones before it proved.

1. The grid is read correctly: `properties_at` is exact for what a linear reader can hold.
2. The sums along a ray are right, wherever the ray is known exactly.
3. The ray itself is the quickest that stays above its source: no other such path beats
   it, it obeys the symmetries that Fermat's principle has, and its direction is the slope
   of the travel time. The ground below the source changes nothing.
4. No ray goes below its source, so far rays are the direct ones and not head waves.
5. An eikonal solver, which shares no code or method with this one, agrees.
6. None of this copies the grid or depends on how it is stored.

Parts 1 to 3 use only the public interface.
"""

import dataclasses
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyproj
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

import hf_simulation as hf
from ground import NEW_ZEALAND, make_sources, simulate

NZTM = pyproj.CRS.from_epsg(2193)
WGS84 = pyproj.Geod(ellps="WGS84")
TO_WGS84 = pyproj.Transformer.from_crs(NZTM, 4326, always_xy=True)
CENTRE_KM = np.array([1500.0, 5200.0])
"""Easting and northing of the station, in Canterbury."""

UNTIMED = settings(deadline=None)
"""The first trace is slow, and so is a busy machine. That is not a failure."""

type Field = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray | np.float64]
"""A value from the distance east, north and down from the station, in km."""


def station_at(east_km: float = 0.0, north_km: float = 0.0) -> hf.Station:
    longitude, latitude = place(np.array(east_km), np.array(north_km))
    return hf.Station(float(longitude), float(latitude), kappa_s=0.045, q_exponent=0.6)


def place(east_km: np.ndarray, north_km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude of positions given from the station."""
    return TO_WGS84.transform(
        1000.0 * (CENTRE_KM[0] + east_km), 1000.0 * (CENTRE_KM[1] + north_km)
    )


def sources_at(points: np.ndarray) -> hf.Sources:
    """Sources at (east, north, down) from the station, (axis, source)."""
    longitude, latitude = place(points[0], points[1])
    return make_sources(
        longitude_deg=longitude, latitude_deg=latitude, depth_km=points[2]
    )


STATION = station_at()
GRIDS = ("slowness_s_km", "density_g_cm3", "qs")
LEVELS = np.concatenate([np.arange(0.0, 4.0, 0.2), np.arange(4.0, 61.0)])


def make_medium(
    speed: Field,
    q: Field = lambda east, north, down: 100.0 + down,
    *,
    step_km: float = 2.0,
    reach_km: float = 80.0,
    levels_km: np.ndarray = LEVELS,
) -> hf.GridMedium:
    """A medium from its speed and Q, with the station in the middle."""
    count = 2 * round(reach_km / step_km) + 1
    across = step_km * (np.arange(count) - count // 2)
    mesh = np.meshgrid(across, across, levels_km, indexing="ij")
    slowness = 1.0 / speed(*mesh) + np.zeros(mesh[0].shape)
    column = hf.Column(levels_km, slowness[count // 2, count // 2], 0 * levels_km + 2.7)
    corner = CENTRE_KM + across[0]
    return hf.GridMedium(
        crs=NZTM,
        corner_km=(corner[0], corner[1]),
        step_km=step_km,
        depth_km=levels_km,
        slowness_s_km=slowness,
        density_g_cm3=np.full_like(slowness, 2.7),
        qs=q(*mesh) + np.zeros(mesh[0].shape),
        columns={(STATION.longitude_deg, STATION.latitude_deg): column},
    )


def directions(rays: hf.Rays, points: np.ndarray) -> np.ndarray:
    """Unit vectors along the rays at their sources, (east, north, down)."""
    # Azimuths are from true north, so find that of grid north: 1 km up the grid.
    here, up = place(points[0], points[1]), place(points[0], points[1] + 1.0)
    grid_north, _, _ = WGS84.inv(*here, *up)
    bearing = rays.azimuth_rad - np.radians(grid_north)
    across = np.sin(rays.takeoff_rad)
    return np.stack(
        [across * np.sin(bearing), across * np.cos(bearing), np.cos(rays.takeoff_rad)]
    )


def time_along(medium: hf.GridMedium, paths: np.ndarray) -> np.ndarray:
    """Travel time along any paths, (axis, path, point), by brute force."""
    middle = 0.5 * (paths[..., 1:] + paths[..., :-1])
    # A source cannot be at the surface, so read a millimetre below it.
    points = np.maximum(middle.reshape(3, -1), [[-np.inf], [-np.inf], [1e-6]])
    speed, _ = medium.properties_at(sources_at(points))
    length = np.linalg.norm(np.diff(paths), axis=0)
    return (length / speed.reshape(length.shape)).sum(-1)


@st.composite
def places(
    draw: st.DrawFn, reach_km: float = 60.0, shallowest_km: float = 1.0
) -> np.ndarray:
    """Between one and six sources around the station."""
    across = st.floats(-reach_km / np.sqrt(2.0), reach_km / np.sqrt(2.0))
    point = st.tuples(across, across, st.floats(shallowest_km, 30.0))
    return np.array(draw(st.lists(point, min_size=1, max_size=6))).T


@st.composite
def smooth_ground(draw: st.DrawFn) -> Field:
    """Ground whose speed grows with depth, and swells and dips sideways by up to 15%.

    The swells are 60 km across or more, so that there is one quickest ray. That is the
    ray `GridMedium` promises to find.
    """
    surface, growth = draw(st.floats(1.5, 4.0)), draw(st.floats(0.0, 0.08))
    swell = draw(st.floats(0.0, 0.15))
    wave = np.array([draw(st.floats(-0.05, 0.05)), draw(st.floats(-0.05, 0.05))])
    phase = draw(st.floats(0.0, 6.28))

    def speed(east: np.ndarray, north: np.ndarray, down: np.ndarray) -> np.ndarray:
        sideways = 1.0 + swell * np.sin(wave[0] * east + wave[1] * north + phase)
        return (surface + growth * down) * sideways

    return speed


@st.composite
def rough_ground(draw: st.DrawFn) -> Field:
    """Ground whose speed jumps at random, up to tenfold, from one column to the next."""
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    slowest = draw(st.floats(0.3, 3.0))
    return lambda east, north, down: rng.uniform(slowest, 3.5, np.shape(east))


def basin(east: np.ndarray, north: np.ndarray, down: np.ndarray) -> np.ndarray:
    """A basin 2 km deep, slow to its floor, whose east edge is a cliff 3 km away.

    The west side is a ramp of 45 degrees. The contrast is 4 to 1."""
    floor = np.where(east < 3.0, np.clip(east + 12.0, 0.0, 2.0), 0.0)
    return np.where(down < floor, 0.8 + 0.1 * down, 3.2 + 0.05 * down)


# --- 1. The grid is read correctly ----------------------------------------------------


@UNTIMED
@given(
    slope=st.tuples(*[st.floats(-1.0, 1.0)] * 3),
    points=places(reach_km=140.0, shallowest_km=0.01),
)
def test_a_linear_field_is_read_exactly_and_continues_past_the_edges(
    slope: tuple[float, float, float], points: np.ndarray
) -> None:
    # A point past an edge has the value at the nearest point of the edge.
    medium = make_medium(
        lambda *_: np.float64(1.0), reach_km=40.0, levels_km=LEVELS[:30]
    )
    limits = np.array([40.0, 40.0, LEVELS[29]])
    scale = np.array(slope) / limits / 4.0

    def linear(points: np.ndarray) -> np.ndarray:
        return 1.0 + np.tensordot(scale, points, 1)

    across = np.arange(-40.0, 41.0, 2.0)
    mesh = np.stack(np.meshgrid(across, across, LEVELS[:30], indexing="ij"))
    medium = dataclasses.replace(
        medium, slowness_s_km=linear(mesh), density_g_cm3=2.0 * linear(-mesh) + 1.0
    )
    inside = np.clip(points, -limits[:, None], limits[:, None])
    speed, density = medium.properties_at(sources_at(points))
    np.testing.assert_allclose(speed, 1.0 / linear(inside), rtol=1e-6)
    np.testing.assert_allclose(density, 2.0 * linear(-inside) + 1.0, rtol=1e-6)


@st.composite
def nested_levels(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """Uneven samples down a column, and some of them, with both ends, as levels."""
    steps = draw(st.lists(st.floats(0.01, 2.0), min_size=1, max_size=30))
    samples = np.append(0.0, np.cumsum(steps))
    keep = draw(st.lists(st.booleans(), min_size=len(steps), max_size=len(steps)))
    return samples, samples[[True, *keep[:-1], True]]


@UNTIMED
@given(levels=nested_levels(), seed=st.integers(0, 2**32 - 1))
def test_levels_keep_the_vertical_travel_time_of_any_samples(
    levels: tuple[np.ndarray, np.ndarray], seed: int
) -> None:
    samples, depth = levels
    values = np.random.default_rng(seed).uniform(0.2, 2.0, samples.size)
    weights = hf.level_weights(samples, depth)
    averaged = weights @ values
    assert np.trapezoid(averaged, depth) == pytest.approx(np.trapezoid(values, samples))
    # They are averages, and not only a way to make the integral come out.
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    assert np.all(weights >= 0.0)
    # Each one is local: it does not see past the levels on either side.
    above, below = depth[:-1, None], depth[1:, None]
    assert not weights[:-1][samples >= below].any()
    assert not weights[1:][samples <= above].any()


@pytest.mark.parametrize("depth", [[0.0, 0.5, 2.0], [0.0, 1.0]])
def test_levels_must_be_among_the_samples(depth: list[float]) -> None:
    with pytest.raises(ValueError, match="every level"):
        hf.level_weights(np.array([0.0, 1.0, 2.0]), np.array(depth))


# --- 2. The sums are right where the ray is known -------------------------------------


@UNTIMED
@given(points=places(), speed=st.floats(0.5, 5.0), q=st.floats(10.0, 500.0))
def test_rays_in_uniform_rock_are_straight(
    points: np.ndarray, speed: float, q: float
) -> None:
    medium = make_medium(
        lambda *_: np.float64(speed), lambda *_: np.float64(q), step_km=80.0
    )
    rays = medium.trace(sources_at(points), STATION)
    chord = np.linalg.norm(points, axis=0)
    np.testing.assert_allclose(rays.length_km, chord, rtol=5e-4)
    np.testing.assert_allclose(rays.time_s, rays.length_km / speed, rtol=1e-5)
    np.testing.assert_allclose(rays.t_star_s, rays.time_s / q, rtol=1e-5)
    np.testing.assert_allclose(directions(rays, points), -points / chord, atol=0.03)
    # The azimuth is from true north, which is 0.9 degrees from grid north here.
    far = np.hypot(points[0], points[1]) > 1.0
    true, _, _ = WGS84.inv(
        *place(points[0], points[1]), *place(0.0 * points[0], 0.0 * points[1])
    )
    turn = (rays.azimuth_rad - np.radians(true))[far]
    np.testing.assert_allclose(np.sin(turn), 0.0, atol=2e-3)


@UNTIMED
@given(
    points=places(),
    surface=st.floats(3.0, 5.0),
    sideways=st.tuples(st.floats(-0.02, 0.02), st.floats(-0.02, 0.02)),
    growth=st.floats(0.0, 0.1),
)
@example(np.array([[60.0], [0.0], [25.0]]), 3.0, (0.0, 0.0), 0.02)  # climbs, and bends
@example(np.array([[50.0], [0.0], [20.0]]), 3.0, (0.0, 0.02), 0.0)  # swings sideways
def test_rays_are_circles_where_speed_changes_steadily(
    points: np.ndarray,
    surface: float,
    sideways: tuple[float, float],
    growth: float,
) -> None:
    # A ray is an arc of a circle, whose centre is on the plane where the speed would be
    # zero. Q is as fast as the speed, so t* is a different integral from the time.
    gradient = np.array([*sideways, growth])
    steepness = np.linalg.norm(gradient)
    assume(steepness > 1e-3)
    normal = gradient / steepness
    speed = surface + gradient @ points
    height, top = speed / steepness, surface / steepness  # from that plane
    chord = np.linalg.norm(points, axis=0)
    plane = -points - normal[:, None] * (
        top - height
    )  # to the station, along the plane
    apart = np.linalg.norm(plane, axis=0)
    assume(np.all(apart > 0.01 * chord))
    plane /= apart
    centre = (apart**2 + top**2 - height**2) / (2.0 * apart)  # from the source
    radius = np.hypot(centre, height)
    first, last = np.arctan2(height, -centre), np.arctan2(top, apart - centre)
    # The arc must be between the surface and the source, or it is not the quickest path
    # that stays there.
    turn = first + (last - first) * np.linspace(0.0, 1.0, 50)[:, None]
    along, up = centre + radius * np.cos(turn), radius * np.sin(turn) - height
    arc = points[:, None] + plane[:, None] * along + normal[:, None, None] * up
    assume(arc[2].min() > -1e-3 and np.all(arc[2].max(axis=0) < points[2] + 1e-3))

    def rock(*mesh: np.ndarray) -> np.ndarray:
        growth = sum(slope * axis for slope, axis in zip(gradient, mesh, strict=True))
        return np.maximum(surface + growth, 0.3)

    medium = make_medium(rock, lambda *mesh: 50.0 * rock(*mesh))
    rays = medium.trace(sources_at(points), STATION)
    time = np.arccosh(1.0 + (steepness * chord) ** 2 / (2.0 * speed * surface))
    np.testing.assert_allclose(rays.time_s, time / steepness, rtol=5e-4)
    np.testing.assert_allclose(rays.length_km, radius * (first - last), rtol=2e-3)
    t_star = (centre / height + (apart - centre) / top) / (50.0 * steepness**2 * radius)
    np.testing.assert_allclose(rays.t_star_s, t_star, rtol=2e-3)
    leaving = (height * plane + centre * normal[:, None]) / radius
    # A ray stops when a step saves under 5 ms. That is more of a bend in a short ray.
    miss = np.abs(directions(rays, points) - leaving).max(axis=0)
    assert np.all(miss < np.where(chord > 10.0, 0.01, 0.04))


@st.composite
def crust(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """Knots of a speed that grows with depth, as steep near the surface as NZCVM's."""
    depth = np.array([0.0, 0.3, 1.0, 3.0, 10.0, 60.0])
    growth = draw(st.tuples(*[st.floats(0.0, 1.0)] * 5))
    return depth, 0.5 + np.cumsum([draw(st.floats(0.0, 1.5)), *growth])


@UNTIMED
@given(knots=crust(), depth=st.floats(3.0, 30.0), slant=st.floats(0.0, 1.5))
@example(
    (
        np.array([0.0, 0.3, 1.0, 3.0, 10.0, 60.0]),
        np.array([0.5, 1.5, 2.5, 3.5, 3.5, 3.5]),
    ),
    3.0,
    0.0,
)
def test_flat_ground_agrees_with_layers(
    knots: tuple[np.ndarray, np.ndarray], depth: float, slant: float
) -> None:
    # `Layers` finds the direct ray by Snell's law. That is one of the paths Fermat's
    # principle permits, so it is never the quicker, and near the source it is the same.
    fine = np.concatenate([np.arange(0.0, 4.0, 0.05), np.arange(4.0, 61.0)])
    # The grid is linear in slowness and Q between its levels, so the layers are as well.
    # Layers that are linear in speed are faster ground, by up to 0.2%.
    step = 0.02
    middle = np.arange(step / 2, 60.0, step)
    at_levels = np.interp(fine, *knots)
    speed = 1.0 / np.interp(middle, fine, 1.0 / at_levels)
    q = np.interp(middle, fine, 50.0 * at_levels)
    layers = hf.Layers(np.full(middle.size, step), speed, 0 * speed + 2.7, q)

    def rock(east: np.ndarray, north: np.ndarray, down: np.ndarray) -> np.ndarray:
        return np.interp(down, *knots)

    medium = make_medium(
        rock,
        lambda *mesh: 50.0 * rock(*mesh),
        step_km=80.0,
        levels_km=fine,
    )
    source = sources_at(np.array([[slant * depth], [0.0], [depth]]))
    found, direct = medium.trace(source, STATION), layers.trace(source, STATION)
    assert found.time_s[0] <= 1.002 * direct.time_s[0]
    if slant < 0.5:
        for name, tolerance in {
            "time_s": 0.005,
            "length_km": 0.01,
            "t_star_s": 0.01,
        }.items():
            assert getattr(found, name)[0] == pytest.approx(
                getattr(direct, name)[0], rel=tolerance
            ), name
        assert found.takeoff_rad[0] == pytest.approx(direct.takeoff_rad[0], abs=0.05)


# --- 3. The ray is the quickest -------------------------------------------------------


@UNTIMED
@given(ground=rough_ground(), q=rough_ground(), points=places())
def test_no_ray_breaks_the_limits_of_the_ground_even_where_it_is_rough(
    ground: Field, q: Field, points: np.ndarray
) -> None:
    medium = make_medium(ground, q, step_km=10.0)
    rays = medium.trace(sources_at(points), STATION)
    chord = np.linalg.norm(points, axis=0)
    slowness, quality = medium.slowness_s_km, medium.qs
    assert np.all(rays.length_km >= (1.0 - 1e-5) * chord)
    # The bounds are sharp in uniform ground, so leave room for single precision.
    for total, part, least, most in (
        (rays.time_s, rays.length_km, slowness.min(), slowness.max()),
        (rays.t_star_s, rays.time_s, 1.0 / quality.max(), 1.0 / quality.min()),
    ):
        assert np.all(total >= (1.0 - 1e-5) * least * part)
        assert np.all(total <= (1.0 + 1e-5) * most * part)


@st.composite
def detours(draw: st.DrawFn, points: np.ndarray) -> np.ndarray:
    """A path above each source to the station that wanders by up to half its range."""
    chord = np.linalg.norm(points, axis=0)
    way = np.linspace(0.0, 1.0, 400)
    size = st.floats(-0.25, 0.25)
    path = points[..., None] * (1.0 - way)
    for wave in (1, 2):
        push = np.array(draw(st.tuples(size, size, size))) / wave
        path = path + push[:, None, None] * chord[:, None] * np.sin(np.pi * wave * way)
    path[2] = np.clip(path[2], 0.0, points[2][:, None])
    return path


@UNTIMED
@given(data=st.data(), ground=smooth_ground(), points=places())
def test_no_other_path_is_quicker(
    data: st.DataObject, ground: Field, points: np.ndarray
) -> None:
    medium = make_medium(ground)
    rays = medium.trace(sources_at(points), STATION)
    straight = points[..., None] * np.linspace(1.0, 0.0, 400)
    for path in (straight, data.draw(detours(points))):
        assert np.all(rays.time_s <= 1.001 * time_along(medium, path))


@UNTIMED
@given(ground=smooth_ground(), points=places(), bearing=st.floats(0.0, 6.28))
def test_direction_is_the_slope_of_the_travel_time(
    ground: Field, points: np.ndarray, bearing: float
) -> None:
    # The eikonal equation: time drops fastest along the ray, by the slowness per km.
    medium = make_medium(ground)
    points = np.maximum(points, [[-np.inf], [-np.inf], [4.0]])
    assume(np.all(np.linalg.norm(points, axis=0) > 10.0))
    rays = medium.trace(sources_at(points), STATION)
    # A ray that runs along the floor at its source is held up by it, so its time has a
    # different slope with depth.
    climbs = directions(rays, points)[2] < -0.1
    ways = [
        [np.cos(bearing), np.sin(bearing), 0.0],
        [-np.sin(bearing), np.cos(bearing), 0.0],
    ]
    step = 2.0
    speed, _ = medium.properties_at(sources_at(points))
    for way in np.array([*ways, [0.0, 0.0, 1.0]]):
        ahead, behind = (
            medium.trace(
                sources_at(points + sign * step * way[:, None]), STATION
            ).time_s
            for sign in (1.0, -1.0)
        )
        slope = speed * (ahead - behind) / (2.0 * step)
        np.testing.assert_allclose(
            -slope[climbs], (way @ directions(rays, points))[climbs], atol=0.05
        )


@UNTIMED
@given(ground=smooth_ground(), points=places())
def test_a_ray_turned_round_is_the_same_ray(ground: Field, points: np.ndarray) -> None:
    # Both ends are at the surface, a millimetre deep, because a station is there.
    medium = make_medium(ground)
    end = points[:, :1] * [[1.0], [1.0], [0.0]] + [[0.0], [0.0], [1e-6]]
    assume(np.linalg.norm(end) > 1.0)
    there = medium.trace(sources_at(end), STATION)
    back = medium.trace(
        sources_at(np.array([[0.0], [0.0], [1e-6]])), station_at(*end[:2, 0])
    )
    for name in ("time_s", "length_km", "t_star_s"):
        np.testing.assert_allclose(
            getattr(back, name),
            getattr(there, name),
            rtol=5e-3,
            atol=5e-3,
            err_msg=name,
        )


@UNTIMED
@given(
    ground=smooth_ground(), points=places(), turns=st.integers(0, 3), flip=st.booleans()
)
def test_turning_or_mirroring_the_world_turns_or_mirrors_the_rays(
    ground: Field, points: np.ndarray, turns: int, flip: bool
) -> None:
    def moved(grid: np.ndarray) -> np.ndarray:
        turned = np.rot90(grid, turns, axes=(0, 1))
        return np.ascontiguousarray(turned[::-1] if flip else turned)

    # `rot90` takes the first axis to the second: east to north.
    quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    turn = np.diag([-1.0 if flip else 1.0, 1.0, 1.0]) @ np.linalg.matrix_power(
        quarter, turns
    )
    medium = make_medium(ground)
    turned = dataclasses.replace(
        medium, **{n: moved(getattr(medium, n)) for n in GRIDS}
    )
    rays = medium.trace(sources_at(points), STATION)
    found = turned.trace(sources_at(turn @ points), STATION)
    for name in ("time_s", "length_km", "t_star_s"):
        np.testing.assert_allclose(getattr(found, name), getattr(rays, name), rtol=2e-3)
    np.testing.assert_allclose(
        directions(found, turn @ points), turn @ directions(rays, points), atol=0.02
    )


@UNTIMED
@given(
    ground=smooth_ground(),
    points=places(),
    shift=st.tuples(st.floats(-50.0, 50.0), st.floats(-50.0, 50.0)),
)
def test_moving_the_world_does_not_change_the_rays(
    ground: Field, points: np.ndarray, shift: tuple[float, float]
) -> None:
    medium = make_medium(ground)
    east, north = medium.corner_km
    moved = dataclasses.replace(medium, corner_km=(east + shift[0], north + shift[1]))
    away = points + np.array([*shift, 0.0])[:, None]
    rays = medium.trace(sources_at(points), STATION)
    found = moved.trace(sources_at(away), station_at(*shift))
    for name in ("time_s", "length_km", "t_star_s"):
        np.testing.assert_allclose(getattr(found, name), getattr(rays, name), rtol=2e-3)
    np.testing.assert_allclose(found.takeoff_rad, rays.takeoff_rad, atol=0.02)


@UNTIMED
@given(
    ground=smooth_ground(),
    points=places(),
    station=st.tuples(st.floats(-20.0, 20.0), st.floats(-20.0, 20.0)),
    more=st.tuples(st.integers(1, 40), st.integers(1, 40)),
)
@example(
    lambda *_: np.float64(3.0), np.array([[9.7], [4.1], [8.0]]), (1.0, 3.0), (1, 2)
)
def test_a_larger_grid_gives_the_same_rays_to_the_last_bit(
    ground: Field,
    points: np.ndarray,
    station: tuple[float, float],
    more: tuple[int, int],
) -> None:
    # A run's grid covers all its stations. So this is what keeps the record of a station
    # the same when the other stations change. The example is midway between columns.
    small = make_medium(ground, reach_km=80.0)
    grids = {
        name: np.pad(getattr(small, name), [(n, 0) for n in more] + [(0, 0)], "edge")
        for name in GRIDS
    }
    east, north = small.corner_km
    corner = east - more[0] * small.step_km, north - more[1] * small.step_km
    large = dataclasses.replace(small, corner_km=corner, **grids)
    rays = small.trace(sources_at(points), station_at(*station))
    found = large.trace(sources_at(points), station_at(*station))
    for field in dataclasses.fields(hf.Rays):
        np.testing.assert_array_equal(
            getattr(found, field.name), getattr(rays, field.name)
        )


@UNTIMED
@given(
    ground=smooth_ground(),
    points=places(reach_km=30.0),
    faster=st.floats(0.5, 2.0),
    larger=st.floats(0.5, 2.0),
)
def test_time_scales_with_size_over_speed(
    ground: Field, points: np.ndarray, faster: float, larger: float
) -> None:
    medium = make_medium(ground)
    scaled = dataclasses.replace(
        medium,
        corner_km=tuple(CENTRE_KM - 80.0 * larger),
        step_km=larger * medium.step_km,
        depth_km=larger * medium.depth_km,
        slowness_s_km=medium.slowness_s_km / faster,
    )
    rays = medium.trace(sources_at(points), STATION)
    found = scaled.trace(sources_at(larger * points), STATION)
    np.testing.assert_allclose(found.length_km, larger * rays.length_km, rtol=5e-3)
    for name in ("time_s", "t_star_s"):
        expected = larger / faster * getattr(rays, name)
        np.testing.assert_allclose(getattr(found, name), expected, rtol=3e-3, atol=5e-3)


@UNTIMED
@given(ground=smooth_ground(), points=places(), share=st.floats(0.0, 0.5))
def test_faster_ground_is_never_slower(
    ground: Field, points: np.ndarray, share: float
) -> None:
    medium = make_medium(ground)
    # Faster only to the east.
    drop = np.linspace(0.0, share, medium.slowness_s_km.shape[0])[:, None, None]
    faster = dataclasses.replace(
        medium, slowness_s_km=medium.slowness_s_km * (1.0 - drop)
    )
    before, after = (m.trace(sources_at(points), STATION) for m in (medium, faster))
    assert np.all(after.time_s <= 1.001 * before.time_s)


# --- 4. No ray goes below its source --------------------------------------------------


@UNTIMED
@given(
    ground=rough_ground(),
    below=rough_ground(),
    points=places(),
    level=st.integers(5, LEVELS.size - 2),
)
def test_the_ground_below_a_source_changes_nothing(
    ground: Field, below: Field, points: np.ndarray, level: int
) -> None:
    # The sources are at or above a level, and everything under it changes.
    points = np.minimum(points, [[np.inf], [np.inf], [LEVELS[level]]])
    medium, other = make_medium(ground, step_km=10.0), make_medium(below, step_km=10.0)
    under = LEVELS > LEVELS[level]
    changed = dataclasses.replace(
        medium,
        **{
            name: np.where(under, getattr(other, name), getattr(medium, name))
            for name in GRIDS
        },
    )
    rays = medium.trace(sources_at(points), STATION)
    found = changed.trace(sources_at(points), STATION)
    assert np.all(rays.takeoff_rad >= np.pi / 2.0)
    for field in dataclasses.fields(hf.Rays):
        np.testing.assert_array_equal(
            getattr(found, field.name), getattr(rays, field.name)
        )


def new_zealand() -> hf.GridMedium:
    """The production layers on a grid 700 km across."""
    levels = np.concatenate(
        [np.arange(0, 20) / 20, np.arange(4, 24) / 4, np.arange(6.0, 61.0)]
    )
    samples = np.union1d(np.arange(12001) / 200, levels)
    weights = hf.level_weights(samples, levels)
    layer = NEW_ZEALAND.index(np.maximum(samples, 1e-6))
    slowness = weights @ (1.0 / NEW_ZEALAND.vs_km_s)[layer]
    loss = weights @ (1.0 / (NEW_ZEALAND.vs_km_s * NEW_ZEALAND.qs))[layer]
    return make_medium(
        lambda *_: 1.0 / slowness,
        lambda *_: slowness / loss,
        step_km=50.0,
        reach_km=350.0,
        levels_km=levels,
    )


def test_far_rays_are_direct_and_not_head_waves() -> None:
    # `Layers` traces the direct ray. Without a floor at the source, rays past 100 km dive
    # to the Moho, and at 300 km are up to 12% early with 21% less t*.
    depth, away = np.meshgrid(np.arange(5.5, 38.6), np.arange(10.0, 301.0, 10.0))
    # The levels blur each jump in speed over 1 km, so keep the sources out of that.
    clear = np.all([np.abs(depth - jump) > 1.0 for jump in (12.0, 27.0, 39.0)], axis=0)
    depth, away = depth[clear], away[clear]
    source = sources_at(np.stack([0.0 * away, away, depth]))
    found = new_zealand().trace(source, STATION)
    direct = NEW_ZEALAND.trace(source, STATION)
    late = found.time_s / direct.time_s - 1.0
    more = found.t_star_s / direct.t_star_s - 1.0
    # A head wave is early, and loses less on its way.
    assert late.min() > -1e-3
    assert more.min() > -0.01
    # Bending stops early for a few rays, so they are late.
    for error in (late, more):
        assert np.quantile(error, 0.95) < 0.005
        assert error.max() < 0.02


# --- 5. An eikonal solver agrees ------------------------------------------------------


def first_arrivals(medium: hf.GridMedium, station: tuple[int, int]) -> np.ndarray:
    """Time from every point of an even grid to a station at a column, second order.

    `eikonalfm` marches a wavefront out from the station, so it finds the first arrival
    and never a local minimum."""
    eikonalfm = pytest.importorskip("eikonalfm")
    speed = 1.0 / medium.slowness_s_km
    steps = (medium.step_km, medium.step_km, float(medium.depth_km[1]))
    start = (*station, 0)
    factor = eikonalfm.factored_fast_marching(speed, start, steps, 2)
    return factor * eikonalfm.distance(speed.shape, steps, start, indexing="ij")


def times_and_first_arrivals(
    medium: hf.GridMedium, east_km: float, nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Places of some grid points (axis, source), their rays' times and first arrivals.

    The first arrivals are through the ground above each source, as the rays are."""
    middle = medium.slowness_s_km.shape[0] // 2
    column = middle + round(east_km / medium.step_km)
    first = np.empty(nodes.shape[1])
    for level in np.unique(nodes[2]):
        above = dataclasses.replace(
            medium,
            depth_km=medium.depth_km[: level + 1],
            **{
                name: np.ascontiguousarray(getattr(medium, name)[..., : level + 1])
                for name in GRIDS
            },
        )
        here = nodes[2] == level
        first[here] = first_arrivals(above, (column, middle))[tuple(nodes[:, here])]
    steps = np.array([medium.step_km, medium.step_km, medium.depth_km[1]])
    points = (nodes - np.array([middle, middle, 0])[:, None]) * steps[:, None]
    rays = medium.trace(sources_at(points), station_at(east_km))
    return points, rays.time_s, first


@settings(max_examples=20, deadline=None)
@given(ground=smooth_ground(), seed=st.integers(0, 2**32 - 1))
def test_times_are_first_arrivals_in_smooth_ground(ground: Field, seed: int) -> None:
    medium = make_medium(
        ground, step_km=1.0, reach_km=40.0, levels_km=np.arange(0.0, 41.0)
    )
    rng = np.random.default_rng(seed)
    nodes = rng.integers([[0], [0], [0]], [[81], [81], [5]], (3, 50))
    nodes[2] = rng.integers(2, 26, 5)[nodes[2]]  # a solution for each depth is slow
    _, time, first = times_and_first_arrivals(medium, 0.0, nodes)
    # The slowness gradient stops at the floor, so a few rays stick before the quickest.
    late = time / first - 1.0
    assert late.min() > -1e-3
    assert np.quantile(late, 0.9) < 1e-3
    assert late.max() < 0.01


def basin_lateness(east_km: float) -> tuple[np.ndarray, np.ndarray]:
    """How late 1,000 rays are at a station by the basin's cliff, and at most how slow.

    The first is over the first arrival, the second over the straight line."""
    medium = make_medium(
        basin, step_km=0.2, reach_km=20.0, levels_km=np.arange(0.0, 15.1, 0.2)
    )
    rng = np.random.default_rng(0)
    nodes = rng.integers([[0], [0], [0]], [[201], [201], [6]], (3, 1000))
    # All are below the basin. A source in it is held in slow ground by the floor.
    nodes[2] = np.array([12, 16, 24, 36, 52, 69])[nodes[2]]
    points, time, first = times_and_first_arrivals(medium, east_km, nodes)
    end = np.array([east_km, 0.0, 0.0])[:, None]
    way = np.linspace(0.0, 1.0, 400)
    straight = points[..., None] * (1.0 - way) + end[..., None] * way
    return time / first - 1.0, time / time_along(medium, straight)


@pytest.mark.parametrize("east_km", [-6.0, 0.0, 8.0])
def test_times_are_near_first_arrivals_in_and_beside_a_sharp_basin(
    east_km: float,
) -> None:
    # Two stations in the basin and one on rock, 3 km or more from the cliff.
    late, _ = basin_lateness(east_km)
    assert late.min() > -0.02  # the solver's own error
    assert np.median(late) < 0.01
    assert np.quantile(late, 0.9) < 0.06
    assert np.quantile(late, 0.99) < 0.12


@pytest.mark.parametrize("east_km", [2.4, 2.8, 3.0, 3.2, 3.6])
def test_beside_a_cliff_rays_can_miss_the_first_arrival(east_km: float) -> None:
    # This is a limit of the method, as PHYSICS.md says. The first arrival climbs the
    # rock beside the cliff and turns into the basin at the last moment. Bending from an
    # arc finds the ray through the basin. That is a ray too, but a later one.
    late, over_straight = basin_lateness(east_km)
    assert late.min() > -0.02
    assert np.median(late) < 0.2
    assert np.quantile(late, 0.9) < 0.4
    assert np.all(over_straight < 1.12)


# --- 6. The grid stays where it is ----------------------------------------------------


@UNTIMED
@given(ground=smooth_ground(), points=places())
def test_how_the_grid_is_stored_changes_nothing(
    tmp_path_factory: pytest.TempPathFactory, ground: Field, points: np.ndarray
) -> None:
    medium = make_medium(ground)
    grids = {}
    for name in GRIDS:
        path = tmp_path_factory.mktemp("grid") / f"{name}.npy"
        np.save(path, getattr(medium, name).astype(np.float32))
        grids[name] = np.load(path, mmap_mode="r")
        assert not grids[name].flags.writeable
    stored = dataclasses.replace(medium, **grids)
    sources = sources_at(points)
    rays, found = medium.trace(sources, STATION), stored.trace(sources, STATION)
    for name in ("time_s", "length_km", "t_star_s", "takeoff_rad"):
        column = getattr(found, name)
        assert column.dtype == np.float64 and type(column) is np.ndarray
        # Round-off can choose the other of two rays that are as quick.
        rtol, atol = (0.0, 0.02) if name == "takeoff_rad" else (2e-3, 0.0)
        np.testing.assert_allclose(column, getattr(rays, name), rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        stored.properties_at(sources), medium.properties_at(sources), rtol=1e-6
    )


def test_no_step_allocates_as_much_as_a_grid() -> None:
    grid = np.full((400, 400, 100), 0.3, np.float32)
    column = hf.Column(*np.array([[0.0, 60.0], [0.3, 0.3], [2.7, 2.7]]))
    sources = sources_at(np.array([[5.0], [5.0], [10.0]]))
    tracemalloc.start()
    medium = hf.GridMedium(
        crs=NZTM,
        corner_km=(CENTRE_KM[0] - 40.0, CENTRE_KM[1] - 40.0),
        step_km=0.2,
        depth_km=np.arange(100.0),
        slowness_s_km=grid,
        density_g_cm3=grid,
        qs=grid,
        columns={(STATION.longitude_deg, STATION.latitude_deg): column},
    )
    medium.properties_at(sources)
    medium.trace(sources, STATION)
    medium.site_gain(sources, STATION, np.array([1.0, 10.0]))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < grid.nbytes / 10


def test_a_grid_of_more_than_2_to_the_31_points_is_read_at_its_far_corner(
    tmp_path: Path,
) -> None:
    # The file is sparse: only the last three slices, where the ray is, take up space.
    shape = (600, 600, 6000)
    assert np.prod(shape) > 2**31
    grid = np.lib.format.open_memmap(
        tmp_path / "grid.npy", mode="w+", dtype=np.float32, shape=shape
    )
    grid[-3:, -8:] = 0.25
    far = 0.2 * (np.array(shape[:2]) - 1.0)
    medium = hf.GridMedium(
        crs=NZTM,
        corner_km=(CENTRE_KM[0] - far[0], CENTRE_KM[1] - far[1]),
        step_km=0.2,
        depth_km=np.linspace(0.0, 59.99, shape[2]),
        slowness_s_km=grid,
        density_g_cm3=grid,
        qs=grid,
        columns={},
    )
    sources = sources_at(np.array([[-0.1], [-0.9], [2.0]]))
    speed, density = medium.properties_at(sources)
    assert (speed[0], density[0]) == (4.0, 0.25)
    # From past the north edge, whose values continue.
    beyond = sources_at(np.array([[0.1], [4.0], [40.0]]))
    chord = np.linalg.norm([0.1, 4.0, 40.0])
    assert medium.trace(beyond, STATION).time_s[0] == pytest.approx(chord / 4, rel=1e-3)


# --- The site gain --------------------------------------------------------------------


@st.composite
def columns(draw: st.DrawFn) -> hf.Column:
    """The ground under a station: any speeds and densities, at uneven depths."""
    thickness = draw(st.lists(st.floats(0.01, 5.0), min_size=2, max_size=12))
    size = len(thickness) + 1
    speed = draw(st.lists(st.floats(0.2, 5.0), min_size=size, max_size=size))
    density = draw(st.lists(st.floats(1.5, 3.3), min_size=size, max_size=size))
    depth = np.append(0.0, np.cumsum(thickness))
    return hf.Column(depth, 1.0 / np.array(speed), np.array(density))


@UNTIMED
@given(column=columns(), data=st.data())
def test_site_gain_is_that_of_layers_with_the_columns_means(
    column: hf.Column, data: st.DataObject
) -> None:
    # Between two levels the column acts as one layer. Put the source in the middle of
    # a layer, where the grid, which has the same levels, has the layer's values too.
    bottom = data.draw(st.integers(0, len(column.depth_km) - 2))
    slowness, density = (
        0.5 * (values[1:] + values[:-1])
        for values in (column.slowness_s_km, column.density_g_cm3)
    )
    depth = 0.5 * (column.depth_km[bottom] + column.depth_km[bottom + 1])
    grid = np.broadcast_to(column.slowness_s_km, (3, 3, len(column.depth_km)))
    medium = hf.GridMedium(
        crs=NZTM,
        corner_km=(CENTRE_KM[0] - 1.0, CENTRE_KM[1] - 1.0),
        step_km=1.0,
        depth_km=column.depth_km,
        slowness_s_km=np.ascontiguousarray(grid),
        density_g_cm3=np.ascontiguousarray(
            np.broadcast_to(column.density_g_cm3, grid.shape)
        ),
        qs=np.ones(grid.shape),
        columns={(STATION.longitude_deg, STATION.latitude_deg): column},
    )
    thickness = np.diff(column.depth_km)
    layers = hf.Layers(thickness, 1.0 / slowness, density, np.ones_like(thickness))
    source = sources_at(np.array([[0.0], [0.0], [depth]]))
    frequency = np.geomspace(0.01, 100.0, 50)
    np.testing.assert_allclose(
        medium.site_gain(source, STATION, frequency),
        layers.site_gain(source, STATION, frequency),
        rtol=1e-9,
    )


@UNTIMED
@given(
    speeds=st.lists(st.floats(0.1, 3.0), min_size=4, max_size=4),
    below=st.floats(0.1, 3.0),
)
def test_vs30_is_30_m_over_the_time_to_cross_it(
    speeds: list[float], below: float
) -> None:
    depth = np.array([0.0, 0.01, 0.02, 0.03, 0.5])
    slowness = 1.0 / np.array([*speeds, below])
    fine = np.linspace(0.0, 0.03, 3001)
    time = np.trapezoid(np.interp(fine, depth, slowness), fine)
    column = hf.Column(depth, slowness, np.full(5, 2.0))
    assert column.vs30 == pytest.approx(30.0 / time, rel=1e-6)


# --- In a simulation ------------------------------------------------------------------


def test_uniform_rock_gives_the_record_that_layers_give() -> None:
    values = np.array([3.5]), np.array([2.7]), np.array([200.0])
    layers = hf.Layers(np.array([np.inf]), *values)
    uniform = make_medium(
        lambda *_: np.float64(3.5), lambda *_: np.float64(200.0), step_km=80.0
    )
    rupture = sources_at(np.array([[10.0, 14.0], [-20.0, -20.0], [8.0, 12.0]]))
    # The rays differ by rounding. With some values of c0 that moves a window by a whole
    # sample, which gives other noise. It does not with this one.
    found, expected = (
        simulate(rupture, ground=ground, station=STATION, duration_s=30.0, c0=2.1)
        for ground in (uniform, layers)
    )
    np.testing.assert_allclose(found, expected, atol=0.01 * np.abs(expected).max())


# --- Bad input ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"crs": pyproj.CRS(4326)}, "projected and in metres"),
        ({"crs": pyproj.CRS(2264)}, "projected and in metres"),  # in US feet
        ({"corner_km": (np.nan, 0.0)}, "corner_km"),
        ({"step_km": 0.0}, "step_km"),
        ({"depth_km": LEVELS + 1.0}, "increase from zero"),
        ({"depth_km": LEVELS[::-1]}, "increase from zero"),
        ({"depth_km": LEVELS[:-1]}, f"{LEVELS.size - 1} levels"),
        ({"qs": np.ones((3, 3, 5))}, "qs has shape"),
        ({"qs": np.ones((LEVELS.size, 5, 5)).T}, "C order"),
        ({"density_g_cm3": np.ones((10, 5, LEVELS.size))[::2]}, "C order"),
        ({n: np.ones((1, 5, LEVELS.size)) for n in GRIDS}, "two columns"),
        ({n: np.ones((5, LEVELS.size)) for n in GRIDS}, "two columns"),
    ],
)
def test_a_grid_that_cannot_be_right_is_refused(changes: dict, message: str) -> None:
    medium = make_medium(lambda *_: np.float64(3.0), step_km=40.0)
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(medium, **changes)


@pytest.mark.parametrize("name", ["slowness_s_km", "qs"])
@pytest.mark.parametrize("value", [np.nan, 0.0, -1.0])
@pytest.mark.parametrize("columns", [5, 6])
def test_a_bad_value_is_found_when_a_ray_crosses_it(
    name: str, value: float, columns: int
) -> None:
    # NaN sends a ray nowhere. That must not index outside the grid, whatever its shape.
    medium = make_medium(lambda *_: np.float64(3.0), step_km=40.0)
    grids = {n: np.ones((columns, columns, LEVELS.size)) for n in GRIDS}
    grids[name] *= value
    source = sources_at(np.array([[1.0], [1.0], [10.0]]))
    with (
        np.errstate(all="ignore"),
        pytest.raises(ValueError, match="more than zero"),
    ):
        dataclasses.replace(medium, **grids).trace(source, STATION)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (([0.0, 1.0], [0.5, 0.0], [2.0, 2.0]), "slowness_s_km"),
        (([0.0, 1.0], [0.5, 0.5], [2.0]), "one value of each"),
        (([0.1, 1.0], [0.5, 0.5], [2.0, 2.0]), "increase from zero"),
        (([0.0], [0.5], [2.0]), "2 or more"),
    ],
)
def test_a_column_that_cannot_be_right_is_refused(
    values: tuple[list[float], ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        hf.Column(*map(np.array, values))


def test_the_site_gain_needs_a_column_that_reaches_the_source() -> None:
    medium = make_medium(lambda *_: np.float64(3.0), step_km=40.0)
    source = sources_at(np.array([[1.0], [1.0], [70.0]]))
    with pytest.raises(ValueError, match="above a source"):
        medium.site_gain(source, STATION, np.array([1.0]))
    with pytest.raises(ValueError, match="no column"):
        medium.site_gain(source, station_at(5.0), np.array([1.0]))
    with pytest.raises(ValueError, match="30 m"):
        _ = hf.Column(*np.array([[0.0, 0.02], [1.0, 1.0], [2.0, 2.0]])).vs30
