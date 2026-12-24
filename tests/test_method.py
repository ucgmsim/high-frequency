"""Properties of the method, from the source spectrum to the record."""

import dataclasses

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from hf_simulation import (
    duration,
    medium,
    radiation,
    simulation,
    sources,
    synthesis,
)

ANGLE = st.floats(-np.pi, np.pi)
ROCK = medium.Layers(*(np.array([value]) for value in (np.inf, 3.5, 2.7, 200.0)))
CRUST = medium.Layers(
    thickness_km=np.array([0.1, 0.4, 2.0, 5.0, 12.0, np.inf]),
    vs_km_s=np.array([0.5, 1.2, 2.4, 3.4, 3.3, 4.5]),  # with a low-velocity layer
    density_g_cm3=np.array([1.8, 2.0, 2.4, 2.7, 2.7, 3.3]),
    qs=np.array([25.0, 60.0, 120.0, 170.0, 165.0, 225.0]),
)


def make_sources(n: int = 1, **columns: float | np.ndarray) -> sources.Sources:
    """`n` sources at 10 km depth in Canterbury, with any columns replaced."""
    defaults = {
        "longitude_deg": 172.0,
        "latitude_deg": -43.5,
        "depth_km": 10.0,
        "area_km2": 4.0,
        "strike_deg": 40.0,
        "dip_deg": 60.0,
        "rake_deg": 120.0,
        "moment_n_m": 1e17,
        "rupture_time_s": 0.0,
        "rupture_speed_fraction": 0.8,
        "stress_drop_bars": 50.0,
    }
    return sources.Sources(
        **{name: np.full(n, value) for name, value in (defaults | columns).items()}
    )


def simulate(rupture: sources.Sources, seed: int = 0, **settings: float) -> np.ndarray:
    station = medium.Station(172.2, -43.4, kappa_s=0.045, q_exponent=0.6)
    options = {"duration_s": 40.0, "dt_s": 0.01} | settings
    rng = np.random.default_rng(seed)
    return simulation.simulate(
        rupture, CRUST, station, duration.BOORE_THOMPSON_2014, rng=rng, **options
    )


# --- Source ---------------------------------------------------------------------------


def test_equal_sources_follow_graves_and_pitarka() -> None:
    # Eq. 12's spectrum, m F f^2 / (1 + F (f/f_ci)^2), with production's sqrt(N) in F.
    n, dl, moment, stress = 30, 2.0, 1e24, 50.0 * 1e21 * 2.0**3
    corner = 2.1 * (0.8 * 3.5) / (np.pi * dl)
    frankel = n * moment / (np.sqrt(n) * stress)
    long_period, effective_corner = sources.brune(
        make_sources(n), np.array(3.5), c0=2.1, c_alpha=0.0
    )
    np.testing.assert_allclose(long_period, frankel * stress)
    np.testing.assert_allclose(effective_corner, corner / np.sqrt(frankel))


@given(
    moment=st.lists(st.floats(1e15, 1e19), min_size=1, max_size=6),
    pieces=st.lists(st.integers(1, 9), min_size=6, max_size=6),
)
def test_dividing_sources_leaves_the_summed_spectrum_alone(
    moment: list[float], pieces: list[int]
) -> None:
    # Each source is cut into its own number of pieces, so the pieces differ in size.
    count = np.array(pieces[: len(moment)])
    whole = make_sources(len(moment), moment_n_m=np.array(moment))
    cut = make_sources(
        count.sum(),
        area_km2=np.repeat(4.0 / count, count),
        moment_n_m=np.repeat(moment / count, count),
    )
    frequency = np.geomspace(0.01, 50.0, 20)[:, None]

    def power(rupture: sources.Sources) -> np.ndarray:
        level, corner = sources.brune(rupture, np.array(3.3), c0=2.0, c_alpha=0.1)
        return ((level / (1.0 + (frequency / corner) ** 2)) ** 2).sum(axis=1)

    np.testing.assert_allclose(power(cut), power(whole), rtol=1e-9)


@pytest.mark.parametrize(
    ("dip", "rake", "expected"),
    [
        (45.0, 90.0, 1 / 1.1),  # a thrust, at full strength
        (20.0, 90.0, 1 / 1.1),
        (45.0, -270.0, 1 / 1.1),  # the same rake, wrapped
        (67.5, 90.0, 1 / 1.05),
        (45.0, 45.0, 1 / 1.05),
        (90.0, 90.0, 1.0),
        (45.0, 180.0, 1.0),
        (45.0, -90.0, 1.0),  # normal faulting
    ],
)
def test_only_dipping_reverse_faults_raise_the_corner(
    dip: float, rake: float, expected: float
) -> None:
    assert sources.corner_scale(np.array(dip), np.array(rake), 0.1) == pytest.approx(
        expected
    )


# --- Path -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("longitude", "latitude", "azimuth_deg"),
    [(172.0, -43.0, 0.0), (172.0, -44.0, 180.0), (172.01, -43.5, 90.0)],
)
def test_azimuth_points_from_the_source_to_the_station(
    longitude: float, latitude: float, azimuth_deg: float
) -> None:
    station = medium.Station(longitude, latitude, kappa_s=0.0, q_exponent=0.0)
    _, azimuth = medium.geodesic(make_sources(), station)
    assert np.degrees(azimuth[0]) == pytest.approx(azimuth_deg, abs=0.01)


@given(depth=st.floats(0.1, 40.0), distance=st.floats(0.0, 500.0))
def test_a_ray_through_uniform_rock_is_straight(depth: float, distance: float) -> None:
    rays = medium.trace(ROCK, np.array([depth]), np.array([distance]))
    slant = np.hypot(depth, distance)
    np.testing.assert_allclose(rays.length_km, slant, rtol=1e-6)
    np.testing.assert_allclose(rays.time_s, slant / 3.5, rtol=1e-6)
    np.testing.assert_allclose(rays.t_star_s, slant / (3.5 * 200.0), rtol=1e-6)
    np.testing.assert_allclose(
        rays.takeoff_rad, np.pi - np.arctan2(distance, depth), atol=1e-6
    )


@given(depth=st.floats(0.05, 40.0), distance=st.floats(0.1, 800.0))
@example(depth=0.5, distance=1.0)  # on an interface
def test_travel_time_grows_with_range_at_the_ray_parameter(
    depth: float, distance: float
) -> None:
    # dT/dX = sin(i) / v holds only for the ray that satisfies Snell's law throughout.
    step = 1e-3 * distance
    ranges = distance + step * np.array([-1.0, 0.0, 1.0])
    rays = medium.trace(CRUST, np.full(3, depth), ranges)
    slope = (rays.time_s[2] - rays.time_s[0]) / (2.0 * step)
    speed = CRUST.vs_km_s[CRUST.index(np.array([depth]))][0]
    assert slope == pytest.approx(np.sin(rays.takeoff_rad[1]) / speed, rel=1e-3)
    assert np.pi / 2 <= rays.takeoff_rad[1] <= np.pi


def test_path_duration_follows_its_table_then_its_tail() -> None:
    model = duration.BOORE_THOMPSON_2014
    np.testing.assert_allclose(model(np.array(model.distance_km)), model.duration_s)
    assert model(np.array([26.0]))[0] == pytest.approx(5.4)  # halfway from 7 to 45 km
    assert model(np.array([370.0]))[0] == pytest.approx(34.2 + 15.6)


# --- Radiation ------------------------------------------------------------------------


@given(strike=ANGLE, dip=ANGLE, rake=ANGLE, azimuth=ANGLE, takeoff=ANGLE)
def test_radiation_is_aki_and_richards(
    strike: float, dip: float, rake: float, azimuth: float, takeoff: float
) -> None:
    # Quantitative Seismology, 2nd ed., eqs. 4.90 and 4.91.
    sin, cos, phi = np.sin, np.cos, azimuth - strike
    expected_sv = (
        sin(rake) * cos(2 * dip) * cos(2 * takeoff) * sin(phi)
        - cos(rake) * cos(dip) * cos(2 * takeoff) * cos(phi)
        + 0.5 * cos(rake) * sin(dip) * sin(2 * takeoff) * sin(2 * phi)
        - 0.5 * sin(rake) * sin(2 * dip) * sin(2 * takeoff) * (1 + sin(phi) ** 2)
    )
    expected_sh = (
        cos(rake) * cos(dip) * cos(takeoff) * sin(phi)
        + cos(rake) * sin(dip) * sin(takeoff) * cos(2 * phi)
        + sin(rake) * cos(2 * dip) * cos(takeoff) * cos(phi)
        - 0.5 * sin(rake) * sin(2 * dip) * sin(takeoff) * sin(2 * phi)
    )
    tensor = radiation.moment_tensor(*map(np.array, (strike, dip, rake)))
    np.testing.assert_allclose(
        radiation.shear_projection(np.array(azimuth), np.array(takeoff)) @ tensor,
        [expected_sv, expected_sh],
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("strike", "dip", "rake", "azimuth", "takeoff"),
    [
        (40.0, 90.0, 180.0, 0.3, 1.7),  # strike-slip, a nearly horizontal ray
        (220.0, 30.0, 90.0, -2.0, 2.3),  # thrust
        (310.0, 60.0, -90.0, 1.2, 3.1),  # normal, a nearly vertical ray
        (75.0, 50.0, 120.0, 2.8, 2.0),  # oblique
    ],
)
def test_the_conical_average_is_what_random_draws_estimate(
    strike: float, dip: float, rake: float, azimuth: float, takeoff: float
) -> None:
    uniform = np.random.default_rng(0).random((5, 400_000))
    cone = (uniform - 0.5) * np.pi / 2
    mechanism = np.radians([strike, dip, rake])

    def lobes(az: np.ndarray, to: np.ndarray, tensor: np.ndarray) -> np.ndarray:
        return np.einsum("nci,ni->cn", radiation.shear_projection(az, to), tensor)

    az = azimuth + cone[0]
    sv, sh = lobes(
        az, takeoff + cone[1], radiation.moment_tensor(*(mechanism + cone[2:].T).T)
    )
    east = np.sqrt(np.mean((sv * np.sin(az) + sh * np.cos(az)) ** 2))
    north = np.sqrt(np.mean((sv * np.cos(az) - sh * np.sin(az)) ** 2))

    low = np.cos(max(takeoff - np.radians(40), np.pi / 2))
    high = np.cos(min(takeoff + np.radians(40), np.pi))
    to = np.arccos(low + (high - low) * uniform[0])
    fixed = np.broadcast_to(radiation.moment_tensor(*mechanism), (to.size, 9))
    sv, _ = lobes(2 * np.pi * uniform[1], to, fixed)
    vertical = np.mean(np.abs(sv * np.sin(to))) / 2

    rupture = make_sources(strike_deg=strike, dip_deg=dip, rake_deg=rake)
    pattern = radiation.radiation(rupture, np.array([azimuth]), np.array([takeoff]))
    np.testing.assert_allclose(pattern[0], [east, north, vertical], rtol=0.01)


# --- Site -----------------------------------------------------------------------------


def test_uniform_rock_does_not_amplify() -> None:
    layers = medium.Layers(
        np.ones(4), *(np.full(4, value) for value in (3.5, 2.7, 200.0))
    )
    np.testing.assert_allclose(
        medium.site_gain(layers, 3, np.geomspace(0.01, 50, 20)), 1.0
    )


def test_site_gain_is_the_impedance_ratio_down_to_a_quarter_wavelength() -> None:
    # At 50 Hz a quarter wavelength is 2.5 m, inside the top layer. At 0.5 Hz the wave has
    # 0.5 s: 0.2 s in the top layer, 1/3 s in the second, so it stops part-way down that.
    high, low = medium.site_gain(CRUST, 3, np.array([50.0, 0.5]))
    source = 3.4 * 2.7
    assert high == pytest.approx(np.sqrt(source / (0.5 * 1.8)))
    speed = (0.2 * 0.5 + 0.3 * 1.2) / 0.5
    density = (0.2 * 1.8 + 0.3 * 2.0) / 0.5
    assert low == pytest.approx(np.sqrt(source / (speed * density)))


def test_layers_below_the_source_do_not_change_the_site_gain() -> None:
    frequency = np.geomspace(0.01, 50, 20)
    deeper = dataclasses.replace(CRUST, vs_km_s=CRUST.vs_km_s + [0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(
        medium.site_gain(CRUST, 3, frequency), medium.site_gain(deeper, 3, frequency)
    )


# --- Synthesis ------------------------------------------------------------------------


@given(length=st.floats(0.5, 300.0))
def test_the_window_has_unit_energy_and_boores_shape(length: float) -> None:
    time, step = np.linspace(0.0, 4.0 * length, 40_001, retstep=True)
    envelope = synthesis.window(time, length)
    assert (envelope**2).sum() * step == pytest.approx(1.0, rel=1e-3)
    assert time[envelope.argmax()] == pytest.approx(0.2 * length, rel=1e-2)
    assert envelope[10_000] == pytest.approx(0.05 * envelope.max(), rel=1e-3)


def test_the_mean_power_spectrum_is_the_model() -> None:
    # One source, so Boore's (1983) spectrum can be written out in full.
    rupture = make_sources(rake_deg=0.0)
    station = medium.Station(172.2, -43.4, kappa_s=0.03, q_exponent=0.4)
    dt, seeds = 0.01, 1000
    records = np.stack(
        [
            simulation.simulate(
                rupture,
                CRUST,
                station,
                duration.GRAVES_PITARKA_2010,
                duration_s=60.0,
                dt_s=dt,
                rng=np.random.default_rng(seed),
            )
            for seed in range(seeds)
        ]
    )
    frequency = np.fft.rfftfreq(records.shape[-1], dt)
    power = (np.abs(dt * np.fft.rfft(records)) ** 2).mean(axis=0)

    distance, azimuth = medium.geodesic(rupture, station)
    rays = medium.trace(CRUST, rupture.depth_km, distance)
    moment, stress = 1e24, 50.0 * 1e21 * 2.0**3
    corner = 2.0 * (0.8 * 3.3) / (np.pi * 2.0) / np.sqrt(moment / stress)
    gain = np.append(0.0, medium.site_gain(CRUST, 4, frequency[1:]))
    model = (
        2.0
        / (4.0 * np.pi * 2.7 * 3.3e5**3)
        * moment
        * (2.0 * np.pi * frequency) ** 2
        / (1.0 + (frequency / corner) ** 2)
        * np.exp(-np.pi * rays.t_star_s * frequency**0.6)
        * np.exp(-np.pi * 0.03 * frequency)
        / (rays.length_km * 1e5)
        * gain
        * radiation.radiation(rupture, azimuth, rays.takeoff_rad).T
    )
    for low, high in [(1, 2), (2, 5), (5, 10), (10, 20), (20, 40)]:
        band = (frequency >= low) & (frequency < high)
        ratio = power[:, band].mean(axis=1) / (model[:, band] ** 2).mean(axis=1)
        np.testing.assert_allclose(ratio, 1.0, atol=0.05, err_msg=f"{low}-{high} Hz")


def test_sources_add_in_power() -> None:
    # Each source alone, with the moment and stress that give it its share of the spectrum
    # of the whole. They differ in range, depth, size, corner and time.
    moment = np.array([1.0, 3.0, 0.5, 2.0]) * 1e17
    area = np.array([4.0, 1.0, 4.0, 2.0])
    whole = {
        "longitude_deg": np.array([172.0, 172.1, 171.6, 171.0]),
        "depth_km": np.array([3.0, 10.0, 6.0, 20.0]),
        "rake_deg": np.array([0.0, 90.0, 120.0, 180.0]),
        "rupture_time_s": np.array([0.0, 2.0, 9.0, 1.0]),
        "stress_drop_bars": np.array([50.0, 80.0, 30.0, 50.0]),
        "area_km2": area,
        "moment_n_m": moment,
    }
    share = area / area.sum()
    alone = whole | {
        "moment_n_m": moment / np.sqrt(share),
        "stress_drop_bars": whole["stress_drop_bars"] * (moment / share / moment.sum()),
    }

    def power(rupture: sources.Sources, seeds: range) -> np.ndarray:
        """Mean energy by component, 5 s of time, and band: below 2, 2-10, 10-50 Hz."""
        records = np.stack([simulate(rupture, seed) for seed in seeds])
        pieces = np.fft.rfft(records.reshape(len(seeds), 3, 8, 500))
        energy = np.square(np.abs(pieces)).mean(axis=0)
        return np.add.reduceat(energy, [0, 10, 50], axis=-1)

    parts = [
        power(make_sources(1, **{k: v[i] for k, v in alone.items()}), range(400))
        for i in range(4)
    ]
    total = power(make_sources(4, **whole), range(1000, 1400))
    expected = np.sum(parts, axis=0)
    loud = expected > 0.01 * expected.max(axis=1, keepdims=True)
    np.testing.assert_allclose(total[loud], expected[loud], rtol=0.15)
    # 400 records leave up to 2.2% of scatter in each of these sums.
    np.testing.assert_allclose(total.sum(1), expected.sum(1), rtol=0.08)


def test_a_few_spectra_stand_for_every_source() -> None:
    rng = np.random.default_rng(0)
    corner, t_star = rng.uniform(0.1, 3.0, (500, 1)), rng.uniform(0.01, 1.5, (500, 1))

    def spectra(frequency: np.ndarray) -> np.ndarray:
        return np.exp(-np.pi * t_star * frequency**0.4) / (
            1 + (frequency / corner) ** 2
        )

    coarse, fine = np.geomspace(0.01, 50.0, 300), np.linspace(0.01, 50.0, 5000)
    weight, basis = synthesis.low_rank(spectra(coarse), coarse, fine)
    assert len(basis) < 20
    # Against a typical source, so the bound holds where a spectrum is far below it.
    typical = np.sqrt(np.square(spectra(fine)).mean(axis=0))
    np.testing.assert_allclose(
        weight @ basis / typical, spectra(fine) / typical, rtol=2e-3, atol=2e-3
    )


def test_modulated_noise_has_the_covariance_asked_for() -> None:
    # From one correlated pair to another: the square root is halfway at the middle.
    first = np.array([[2.0, 1.0], [1.0, 1.0]])
    last = np.array([[0.5, -0.4], [-0.4, 1.0]])
    n_step, draws = 4, 40_000
    nodes = np.stack([np.array([first @ first] * draws), [last @ last] * draws])
    noise = synthesis.modulated_noise(nodes, n_step, np.random.default_rng(0))
    assert noise.shape == (draws, 2, n_step)
    for step, root in ((0, first), (2, (first + last) / 2)):
        got = np.cov(noise[..., step].T)
        # `root` is only its own covariance's symmetric root if it is positive definite.
        np.testing.assert_allclose(got, root @ root, atol=0.12)
    across = np.corrcoef(noise[:, 0, 0], noise[:, 0, 1])[0, 1]
    assert abs(across) < 0.02


def test_energy_arrives_with_the_wave_and_lasts_as_long_as_the_window() -> None:
    # The window starts a fifth of its length T before the wave arrives. Its square is a
    # gamma distribution, with b = 1.253 in t^b, and so a mean of 0.2 T (2b + 1) / 2b.
    station = medium.Station(172.2, -43.4, kappa_s=0.045, q_exponent=0.6)
    rupture = make_sources(rupture_time_s=12.0)
    distance, _ = medium.geodesic(rupture, station)
    arrival = 12.0 + medium.trace(CRUST, rupture.depth_km, distance).time_s[0]
    _, corner = sources.brune(rupture, np.array(3.3), c0=2.0, c_alpha=0.1)
    path = duration.BOORE_THOMPSON_2014(np.hypot(distance, 10.0))
    length = 2.12 * (1.0 / corner[0] + path[0])

    records = [simulate(rupture, seed, duration_s=80.0) for seed in range(200)]
    power = np.square(records).mean(axis=(0, 1))
    mean_s = (power * np.arange(power.size) * 0.01).sum() / power.sum()
    expected = arrival - 0.2 * length + 0.2 * length * (1.0 + 1.0 / (2.0 * 1.253))
    assert mean_s == pytest.approx(expected, abs=0.02 * length)


def test_a_source_that_arrives_after_the_record_adds_nothing() -> None:
    assert not simulate(make_sources(rupture_time_s=500.0)).any()


def test_a_source_without_moment_changes_nothing() -> None:
    moment = np.array([1e17, 0.0, 2e17])
    three = make_sources(3, moment_n_m=moment, rupture_time_s=np.array([0.0, 1.0, 2.0]))
    two = make_sources(
        2, moment_n_m=moment[[0, 2]], rupture_time_s=np.array([0.0, 2.0])
    )
    np.testing.assert_allclose(simulate(three), simulate(two), rtol=1e-9)


@pytest.mark.parametrize(
    ("duration", "dt", "samples"), [(40.0, 0.01, 4000), (30.0, 0.004, 7500)]
)
def test_the_record_has_every_sample_asked_for(
    duration: float, dt: float, samples: int
) -> None:
    # 30 s at 0.004 s lost its last sample to truncation in the port (#32).
    record = simulate(make_sources(), duration_s=duration, dt_s=dt)
    assert record.shape == (3, samples)


def test_the_seed_fixes_the_record() -> None:
    np.testing.assert_array_equal(
        simulate(make_sources(), 1), simulate(make_sources(), 1)
    )
    assert not np.array_equal(simulate(make_sources(), 1), simulate(make_sources(), 2))
