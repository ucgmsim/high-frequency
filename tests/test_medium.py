"""Theorems about the rays, the attenuation, the site gain and the path duration.

They are for any stack of layers. `CRUST` is always one of the examples.
"""

import dataclasses

import numpy as np
import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st

from ground import CRUST, crusts, make_sources
from hf_simulation import duration, medium
from hf_simulation.types import Vector

DEPTH = st.floats(0.05, 40.0)
DISTANCE = st.floats(0.0, 800.0)
FREQUENCY = np.geomspace(0.01, 50.0, 40)
MISS_S = 1e-5  # `_trace` stops 1e-6 km from the station, or 3e-6 s at 0.3 km/s


def trace(
    layers: medium.Layers, depth_km: float, distance_km: float | Vector
) -> medium.Rays:
    """The rays from one depth to each distance."""
    distance = np.atleast_1d(distance_km)
    return medium._trace(
        layers, np.full(distance.shape, depth_km), distance, np.zeros(distance.shape)
    )


def crossed(layers: medium.Layers, depth_km: float) -> tuple[Vector, Vector]:
    """The thickness and speed of the rock in each layer above a source."""
    edges = np.minimum(np.append(layers.top_km, np.inf), depth_km)
    thick = np.diff(edges)
    return thick[thick > 0.0], layers.vs_km_s[thick > 0.0]


def slowness(layers: medium.Layers, depth_km: float, rays: medium.Rays) -> Vector:
    """The ray parameter, sin(i) / v, from the direction at the source."""
    return np.sin(rays.takeoff_rad) / crossed(layers, depth_km)[1][-1]


def split(layers: medium.Layers, part: float) -> medium.Layers:
    """The same rock, with each layer written as two."""
    thickness = np.where(np.isinf(layers.thickness_km), 1.0, layers.thickness_km)
    return medium.Layers(
        np.outer(thickness, [part, 1.0 - part]).ravel(),
        *(
            np.repeat(column, 2)
            for column in (layers.vs_km_s, layers.density_g_cm3, layers.qs)
        ),
    )


# --- Rays -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("longitude", "latitude", "azimuth_deg"),
    [(172.0, -43.0, 0.0), (172.0, -44.0, 180.0), (172.01, -43.5, 90.0)],
)
def test_azimuth_points_from_the_source_to_the_station(
    longitude: float, latitude: float, azimuth_deg: float
) -> None:
    station = medium.Station(longitude, latitude, kappa_s=0.0, q_exponent=0.0)
    _, azimuth = medium._geodesic(make_sources(), station)
    assert np.degrees(azimuth[0]) == pytest.approx(azimuth_deg, abs=0.01)


@given(
    depth=DEPTH, distance=DISTANCE, speed=st.floats(0.3, 5.0), qs=st.floats(10.0, 500.0)
)
@example(depth=10.0, distance=30.0, speed=3.5, qs=200.0)
def test_a_ray_through_uniform_rock_is_straight(
    depth: float, distance: float, speed: float, qs: float
) -> None:
    rock = medium.Layers(*(np.array([value]) for value in (np.inf, speed, 2.7, qs)))
    rays = trace(rock, depth, distance)
    slant = np.hypot(depth, distance)
    np.testing.assert_allclose(rays.length_km, slant, atol=1e-5)
    np.testing.assert_allclose(rays.time_s, slant / speed, atol=MISS_S)
    np.testing.assert_allclose(rays.t_star_s, slant / (speed * qs), atol=MISS_S)
    np.testing.assert_allclose(
        rays.takeoff_rad, np.pi - np.arctan2(distance, depth), atol=1e-6
    )


@given(layers=crusts(), depth=DEPTH, distance=DISTANCE)
@example(layers=CRUST, depth=10.0, distance=30.0)
@example(layers=CRUST, depth=0.5, distance=1.0)  # on an interface
def test_a_ray_that_obeys_snells_law_reaches_the_station(
    layers: medium.Layers, depth: float, distance: float
) -> None:
    # Follow the ray up from its direction at the source, with sin(i) = p v in each layer.
    rays = trace(layers, depth, distance)
    thick, speed = crossed(layers, depth)
    sine = slowness(layers, depth, rays) * speed
    # At grazing incidence the angle no longer resolves the range, so do not test it there.
    cosine = np.sqrt(np.maximum(1.0 - sine**2, 0.0))
    if cosine.min() > 1e-5:
        assert (thick * sine / cosine).sum() == pytest.approx(distance, abs=1e-3)
        assert rays.length_km[0] == pytest.approx((thick / cosine).sum(), abs=1e-3)
    assert np.pi / 2 <= rays.takeoff_rad[0] <= np.pi  # it leaves upwards


@given(
    layers=crusts(),
    depth=DEPTH,
    distance=DISTANCE,
    shares=st.lists(st.floats(0.0, 1.0), min_size=6, max_size=6),
    part=st.floats(0.0, 1.0),
)
@example(CRUST, 10.0, 30.0, [0.1, 0.1, 0.2, 0.6, 0.0, 0.0], 0.9)
def test_no_other_path_is_faster(
    layers: medium.Layers,
    depth: float,
    distance: float,
    shares: list[float],
    part: float,
) -> None:
    # Fermat's principle, with a certificate. Let h_j be the thickness of each layer that
    # the ray crosses. A path that goes x_j sideways in each takes
    #     T(x) = sum sqrt(h_j^2 + x_j^2) / v_j,    sum x_j = X.
    # For any p <= 1 / max(v), Cauchy & Schwarz gives the lower bound
    #     L(p) = p X + sum h_j sqrt(1 / v_j^2 - p^2) <= T(x).
    # So a time that is above every L and below every T is the least, and it is attained
    # if it equals L at its own p.
    time = trace(layers, depth, distance).time_s[0]
    thick, speed = crossed(layers, depth)

    def lower(p: float) -> float:
        rest = np.sqrt(np.maximum(1.0 / speed**2 - p**2, 0.0))
        return p * distance + (thick * rest).sum()

    share = np.array(shares[: len(thick)]) + 1e-9
    sideways = distance * share / share.sum()
    assert time <= (np.hypot(thick, sideways) / speed).sum() + MISS_S
    assert time >= lower(part / speed.max()) - MISS_S
    p = slowness(layers, depth, trace(layers, depth, distance))[0]
    assert time == pytest.approx(lower(p), abs=MISS_S)


@given(
    layers=crusts(), depth=DEPTH, distance=st.floats(0.1, 800.0), step=st.floats(1, 50)
)
@example(layers=CRUST, depth=10.0, distance=30.0, step=1.0)
@example(layers=CRUST, depth=0.5, distance=1.0, step=1.0)  # on an interface
def test_travel_time_grows_with_range_at_the_ray_parameter(
    layers: medium.Layers, depth: float, distance: float, step: float
) -> None:
    # dT/dX = p, and p increases with X. So by the mean value theorem the slope of any
    # chord is between the ray parameters at its ends.
    rays = trace(layers, depth, np.array([distance, distance + step]))
    near, far = slowness(layers, depth, rays)
    chord = (rays.time_s[1] - rays.time_s[0]) / step
    assert near - 2 * MISS_S <= chord <= far + 2 * MISS_S


# --- Attenuation ----------------------------------------------------------------------


@given(layers=crusts(), depth=DEPTH, distance=DISTANCE, q=st.floats(10.0, 500.0))
@example(layers=CRUST, depth=10.0, distance=30.0, q=200.0)
def test_t_star_is_the_travel_time_over_q(
    layers: medium.Layers, depth: float, distance: float, q: float
) -> None:
    # Two laws of Q for which the integral of dt / Q is known from the ray alone.
    uniform = dataclasses.replace(layers, qs=np.full(len(layers.qs), q))
    rays = trace(uniform, depth, distance)
    np.testing.assert_allclose(rays.t_star_s, rays.time_s / q)
    # Q = q / v, so that dt / Q = v dt / q, which is length / q.
    inverse = dataclasses.replace(layers, qs=q / layers.vs_km_s)
    rays = trace(inverse, depth, distance)
    np.testing.assert_allclose(rays.t_star_s, rays.length_km / q)


@given(layers=crusts(), depth=DEPTH, distance=DISTANCE)
@example(layers=CRUST, depth=10.0, distance=30.0)
def test_each_layer_adds_its_own_loss(
    layers: medium.Layers, depth: float, distance: float
) -> None:
    # Let one layer lose energy at a time, and the losses add to the whole.
    total = 0.0
    for layer in range(len(layers.qs)):
        alone = np.where(np.arange(len(layers.qs)) == layer, layers.qs, 1e30)
        rays = trace(dataclasses.replace(layers, qs=alone), depth, distance)
        total += rays.t_star_s[0]
    assert trace(layers, depth, distance).t_star_s[0] == pytest.approx(total)


# --- Site -----------------------------------------------------------------------------


@given(layers=crusts(max_layers=1), count=st.integers(1, 5))
def test_uniform_rock_does_not_amplify(layers: medium.Layers, count: int) -> None:
    same = medium.Layers(
        np.ones(count),
        *(
            np.repeat(column, count)
            for column in (layers.vs_km_s, layers.density_g_cm3, layers.qs)
        ),
    )
    np.testing.assert_allclose(medium._site_gain(same, count - 1, FREQUENCY), 1.0)


@given(layers=crusts(), data=st.data())
@example(layers=CRUST, data=None)
def test_site_gain_goes_from_one_to_the_whole_impedance_ratio(
    layers: medium.Layers, data: st.DataObject | None
) -> None:
    bottom = 3 if data is None else data.draw(st.integers(0, len(layers.qs) - 1))
    speed, density = layers.vs_km_s[: bottom + 1], layers.density_g_cm3[: bottom + 1]
    impedance = speed * density
    # A quarter of a very long wave is nearly all below the layers. A quarter of a very
    # short one is all in the top layer.
    slow, fast = 1e-9, 0.25 / (0.99 * layers.thickness_km[0] / speed[0])
    low, high = medium._site_gain(layers, bottom, np.array([slow, max(fast, 1.0)]))
    assert low == pytest.approx(1.0, abs=1e-6)
    assert high == pytest.approx(np.sqrt(impedance[-1] / impedance[0]))
    # Between them, the average rock is no softer or harder than the rock it averages.
    gain = medium._site_gain(layers, bottom, FREQUENCY)
    softest, hardest = speed.min() * density.min(), speed.max() * density.max()
    assert (gain >= np.sqrt(impedance[-1] / hardest) * (1 - 1e-9)).all()
    assert (gain <= np.sqrt(impedance[-1] / softest) * (1 + 1e-9)).all()


def test_site_gain_is_the_impedance_ratio_down_to_a_quarter_wavelength() -> None:
    # At 50 Hz a quarter wavelength is 2.5 m, inside the top layer. At 0.5 Hz the wave has
    # 0.5 s: 0.2 s in the top layer, 1/3 s in the second, so it stops part-way down that.
    high, low = medium._site_gain(CRUST, 3, np.array([50.0, 0.5]))
    source = 3.4 * 2.7
    assert high == pytest.approx(np.sqrt(source / (0.5 * 1.8)))
    speed = (0.2 * 0.5 + 0.3 * 1.2) / 0.5
    density = (0.2 * 1.8 + 0.3 * 2.0) / 0.5
    assert low == pytest.approx(np.sqrt(source / (speed * density)))


# --- Rays and site gain ---------------------------------------------------------------


@given(layers=crusts(), depth=DEPTH, distance=DISTANCE, part=st.floats(0.01, 0.99))
@example(layers=CRUST, depth=10.0, distance=30.0, part=0.5)
def test_writing_a_layer_as_two_changes_nothing(
    layers: medium.Layers, depth: float, distance: float, part: float
) -> None:
    # At an interface, rounding decides which layer holds the source, so keep off them.
    assume(np.abs(layers.top_km - depth).min() > 1e-6)
    finer = split(layers, part)
    for name, column in vars(trace(layers, depth, distance)).items():
        found = getattr(trace(finer, depth, distance), name)
        np.testing.assert_allclose(found, column, atol=1e-5, rtol=1e-6, err_msg=name)
    np.testing.assert_allclose(
        medium._site_gain(finer, finer.index(np.array([depth]))[0], FREQUENCY),
        medium._site_gain(layers, layers.index(np.array([depth]))[0], FREQUENCY),
        rtol=1e-9,
    )


@given(
    layers=crusts(),
    below=crusts(),
    depth=DEPTH,
    distance=DISTANCE,
)
@example(layers=CRUST, below=CRUST, depth=10.0, distance=30.0)
def test_the_rock_below_the_source_has_no_effect(
    layers: medium.Layers, below: medium.Layers, depth: float, distance: float
) -> None:
    source = layers.index(np.array([depth]))[0]
    bottom = depth - layers.top_km[source] + 0.1  # puts an interface under the source
    changed = medium.Layers(
        np.concatenate([layers.thickness_km[:source], [bottom], below.thickness_km]),
        *(
            np.concatenate([getattr(layers, name)[: source + 1], getattr(below, name)])
            for name in ("vs_km_s", "density_g_cm3", "qs")
        ),
    )
    for name, column in vars(trace(layers, depth, distance)).items():
        found = getattr(trace(changed, depth, distance), name)
        np.testing.assert_allclose(found, column, rtol=1e-12, err_msg=name)
    np.testing.assert_array_equal(
        medium._site_gain(changed, source, FREQUENCY),
        medium._site_gain(layers, source, FREQUENCY),
    )


# --- Path duration --------------------------------------------------------------------


@st.composite
def path_durations(draw: st.DrawFn) -> duration.PathDuration:
    """Any table that is permitted."""
    steps = draw(st.lists(st.floats(1.0, 200.0), max_size=7))
    seconds = st.floats(0.0, 100.0)
    return duration.PathDuration(
        tuple(np.cumsum([0.0, *steps])),
        tuple(draw(seconds) for _ in range(len(steps) + 1)),
        draw(st.floats(0.0, 1.0)),
    )


@given(model=path_durations(), part=st.floats(0.0, 1.0), beyond=st.floats(0.0, 500.0))
@example(duration.GRAVES_PITARKA_2010, 0.5, 100.0)
@example(duration.BOORE_THOMPSON_2014, 0.5, 100.0)
@example(duration.BOORE_THOMPSON_2015, 0.5, 100.0)
def test_path_duration_follows_its_table_then_its_tail(
    model: duration.PathDuration, part: float, beyond: float
) -> None:
    knots, seconds = np.array(model.distance_km), np.array(model.duration_s)
    np.testing.assert_allclose(model(knots), seconds)
    between = (1.0 - part) * knots[:-1] + part * knots[1:]
    chord = (1.0 - part) * seconds[:-1] + part * seconds[1:]
    np.testing.assert_allclose(model(between), chord, atol=1e-9)
    past = model(knots[-1:] + beyond)[0]
    assert past - seconds[-1] == pytest.approx(model.tail_s_km * beyond, abs=1e-9)


@pytest.mark.parametrize(
    ("model", "distance", "seconds"),
    [
        (duration.GRAVES_PITARKA_2010, 100.0, 6.3),
        (duration.BOORE_THOMPSON_2014, 26.0, 5.4),  # halfway from 7 to 45 km
        (duration.BOORE_THOMPSON_2014, 370.0, 34.2 + 15.6),
        (duration.BOORE_THOMPSON_2015, 25.0, 10.05),  # halfway from 15 to 35 km
        (duration.BOORE_THOMPSON_2015, 700.0, 69.1 + 11.1),
    ],
)
def test_the_published_path_durations(
    model: duration.PathDuration, distance: float, seconds: float
) -> None:
    assert model(np.array([distance]))[0] == pytest.approx(seconds)
