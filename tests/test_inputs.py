"""What the input tables accept, and the helpers that fill them in."""

import dataclasses
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ground import STATION, make_sources, simulate
from hf_simulation import duration, medium, simulation, sources

GRID: dict[str, Any] = {
    "longitude_deg": np.array([[172.0, 172.1], [172.2, 172.3]]),
    "depth_km": np.array([[5.0], [7.0]]),
}


def make_layers(**columns: Any) -> medium.Layers:
    """Three layers, with any columns replaced."""
    defaults: dict[str, Any] = {
        "thickness_km": [1.0, 5.0, 0.0],
        "vs_km_s": [1.0, 3.0, 4.0],
        "density_g_cm3": [2.0, 2.5, 3.0],
        "qs": [50.0, 150.0, 200.0],
    }
    return medium.Layers(**(defaults | columns))


def test_grids_and_scalars_become_one_row_per_source() -> None:
    table = make_sources(**GRID)
    np.testing.assert_array_equal(table.longitude_deg, [172.0, 172.1, 172.2, 172.3])
    np.testing.assert_array_equal(table.depth_km, [5.0, 5.0, 7.0, 7.0])
    np.testing.assert_array_equal(table.rake_deg, [120.0] * 4)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("longitude_deg", np.nan),
        ("latitude_deg", 90.5),
        ("depth_km", 0.0),
        ("area_km2", -1.0),
        ("moment_n_m", np.array([[1e17, -1.0]])),
        ("rupture_time_s", np.inf),
        ("rupture_speed_fraction", 0.0),
        ("stress_drop_bars", 0.0),
    ],
)
def test_sources_refuse_what_cannot_radiate(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=field):
        make_sources(**(GRID | {field: value}))


def test_an_error_gives_the_first_bad_index() -> None:
    depth = np.array([[5.0, 6.0], [-1.0, np.nan]])
    with pytest.raises(ValueError, match=r"depth_km .* got -1.0 at index \(1, 0\)"):
        make_sources(**(GRID | {"depth_km": depth}))


def test_a_rupture_can_have_a_plane_without_moment_but_not_only_those() -> None:
    table = make_sources(**GRID)
    still = make_sources(**(GRID | {"moment_n_m": 0.0}))
    whole = simulate(table)
    np.testing.assert_array_equal(simulate(sources.concatenate([still, table])), whole)
    with pytest.raises(ValueError, match="moment_n_m"):
        simulate(still)


def test_concatenate_undoes_where() -> None:
    table = make_sources(**GRID)
    halves = table.where(np.arange(4) < 1), table.where(np.arange(4) >= 1)
    joined = sources.concatenate(halves)
    for name, column in vars(table).items():
        np.testing.assert_array_equal(getattr(joined, name), column)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("thickness_km", [0.0, 5.0, 1.0]),
        ("vs_km_s", [1.0, np.nan, 4.0]),
        ("density_g_cm3", [2.0, 2.5]),
        ("qs", [50.0, 150.0, 0.0]),
    ],
)
def test_layers_refuse_impossible_rock(field: str, value: list[float]) -> None:
    with pytest.raises(ValueError, match=f"{field}|one value of each property"):
        make_layers(**{field: value})


@pytest.mark.parametrize("last", [0.0, 999.0, np.inf, np.nan])
def test_the_half_space_can_have_any_thickness(last: float) -> None:
    layers = make_layers(thickness_km=[1.0, 5.0, last])
    np.testing.assert_array_equal(layers.top_km, [0.0, 1.0, 6.0])
    np.testing.assert_array_equal(layers.index(np.array([0.5, 1.0, 900.0])), [0, 0, 2])


@pytest.mark.parametrize(
    ("field", "value"),
    [("latitude_deg", -91.0), ("kappa_s", -0.01), ("q_exponent", np.nan)],
)
def test_stations_refuse_impossible_values(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(STATION, **{field: value})


@pytest.mark.parametrize(
    ("distance", "seconds"),
    [((0.0, 5.0), (0.0,)), ((1.0,), (0.0,)), ((0.0, 0.0), (0.0, 1.0))],
)
def test_a_path_duration_needs_increasing_knots(
    distance: tuple[float, ...], seconds: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError, match="distance_km"):
        duration.PathDuration(distance, seconds, 0.1)


@pytest.mark.parametrize(
    ("field", "table"),
    [
        ("distance_km", ((0.0, np.nan), (0.0, 1.0), 0.1)),
        ("duration_s", ((0.0, 5.0), (0.0, -1.0), 0.1)),
        ("tail_s_km", ((0.0,), (0.0,), np.nan)),
    ],
)
def test_a_path_duration_is_finite_and_not_negative(field: str, table: Any) -> None:
    with pytest.raises(ValueError, match=field):
        duration.PathDuration(*table)


@pytest.mark.parametrize("field", ["duration_s", "dt_s"])
def test_a_record_needs_a_length_and_a_step(field: str) -> None:
    zero: dict[str, Any] = {field: 0.0}
    with pytest.raises(ValueError, match=field):
        simulate(make_sources(**GRID), **zero)


@given(
    strike=st.floats(0.0, 360.0), dip=st.floats(1.0, 90.0), latitude=st.floats(-70, 70)
)
def test_a_plane_lies_along_strike_and_dips_to_the_right(
    strike: float, dip: float, latitude: float
) -> None:
    longitude, latitudes, depth = sources.plane_centres(
        172.0,
        latitude,
        strike_deg=strike,
        dip_deg=dip,
        top_depth_km=2.0,
        cell_length_km=3.0,
        cell_width_km=2.0,
        shape=(3, 4),
    )
    down = np.array([1.0, 3.0, 5.0])
    np.testing.assert_allclose(depth[:, 0], 2.0 + down * np.sin(np.radians(dip)))
    np.testing.assert_allclose(np.ptp(depth, axis=1), 0.0, atol=1e-12)
    for row in range(3):
        for column, along in enumerate([-4.5, -1.5, 1.5, 4.5]):
            azimuth, _, metres = sources.WGS84.inv(
                172.0, latitude, longitude[row, column], latitudes[row, column]
            )
            turn = np.radians(azimuth - strike)
            assert metres * np.cos(turn) == pytest.approx(1000.0 * along, abs=0.01)
            across = 1000.0 * down[row] * np.cos(np.radians(dip))
            assert metres * np.sin(turn) == pytest.approx(across, abs=0.01)


def test_rupture_slows_in_both_weak_zones() -> None:
    depth = np.array([0.0, 5.0, 6.5, 8.0, 15.0, 17.5, 20.0, 40.0])
    fraction = sources.rupture_speed_fraction(depth, 10.0, shallow=0.5, deep=0.7)
    np.testing.assert_allclose(
        fraction / 0.8, [0.5, 0.5, 0.75, 1.0, 1.0, 0.85, 0.7, 0.7]
    )


def test_the_deep_zone_starts_below_the_hypocentre() -> None:
    fraction = sources.rupture_speed_fraction(np.array([22.0, 24.5, 27.0]), 22.0)
    np.testing.assert_allclose(fraction, [0.8, 0.64, 0.48])


def test_rupture_speed_scatters_log_normally_up_to_a_ceiling() -> None:
    rng = np.random.default_rng(0)
    fraction = np.full(100_000, 0.8)
    logs = np.log(sources.scatter_rupture_speed(fraction, rng=rng) / 0.8)
    assert logs.mean() == pytest.approx(0.0, abs=2e-3)
    assert logs.std() == pytest.approx(0.1, rel=0.02)
    wild = sources.scatter_rupture_speed(fraction, rng=rng, sigma=2.0)
    assert wild.max() == 1.4


def test_rupture_speed_is_multiplied_by_the_noise() -> None:
    # A twin generator draws the same normals, so the noise of each source is known.
    fraction = np.array([0.3, 0.5, 0.8, 1.0, 1.3])
    normal = np.random.default_rng(7).standard_normal(fraction.shape)
    scattered = sources.scatter_rupture_speed(
        fraction, rng=np.random.default_rng(7), sigma=0.2
    )
    expected = np.minimum(fraction * np.exp(0.2 * normal), 1.4)
    np.testing.assert_allclose(scattered, expected, rtol=1e-12)
    # A positive normal draw speeds the rupture up, short of the ceiling.
    faster = (normal > 0.0) & (expected < 1.4)
    assert faster.any()
    assert (scattered[faster] > fraction[faster]).all()


# --- Seeds ----------------------------------------------------------------------------


def test_a_seed_belongs_to_a_name() -> None:
    names = ["CHCH", "REHS", "ōtaki", "HVSC"]
    seeds = simulation.station_seeds(1234, names)
    backwards = simulation.station_seeds(1234, names[::-1])
    np.testing.assert_array_equal(backwards[::-1], seeds)
    assert len(set(seeds) | set(simulation.station_seeds(1235, names))) == 8


def test_seeds_are_the_ones_earlier_releases_gave() -> None:
    np.testing.assert_array_equal(
        simulation.station_seeds(1234, ["CHCH", "REHS"]),
        np.array([1905741496502012377, 9217474847177758846], np.uint64),
    )
