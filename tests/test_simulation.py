"""Properties of the record that `simulate` gives, and of the media that it takes."""

import dataclasses

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from ground import CRUST, STATION, crusts, make_sources
from hf_simulation import duration, medium, radiation, simulation, sources
from hf_simulation.sources import Sources
from hf_simulation.types import Matrix, Vector


def simulate(
    rupture: sources.Sources,
    seed: int = 0,
    ground: medium.Medium = CRUST,
    **settings: float,
) -> Matrix:
    options = {"duration_s": 40.0, "dt_s": 0.01, "c0": 2.0, "c_alpha": 0.1} | settings
    rng = np.random.default_rng(seed)
    return simulation.simulate(
        rupture, ground, STATION, duration.BOORE_THOMPSON_2014, rng=rng, **options
    )


# --- Other media ----------------------------------------------------------------------


class Gradient:
    """Rock whose speed grows with depth, 2 + 0.1 z km/s, so that rays are circles."""

    surface, gradient, density, q = 2.0, 0.1, 2.7, 200.0

    def properties_at(self, sources: Sources) -> tuple[Vector, Vector]:
        speed = self.surface + self.gradient * sources.depth_km
        return speed, np.full_like(speed, self.density)

    def trace(self, sources: Sources, station: medium.Station) -> medium.Rays:
        range_km, azimuth = medium._geodesic(sources, station)
        speed, _ = self.properties_at(sources)
        # The circle's centre is where the speed would be zero, `along` from the source.
        rise = speed / self.gradient
        top = self.surface / self.gradient
        along = (range_km**2 + top**2 - rise**2) / (2.0 * range_km)
        radius = np.hypot(along, rise)
        chord = np.hypot(range_km, sources.depth_km)
        time = np.arccosh(
            1.0 + (self.gradient * chord) ** 2 / (2.0 * speed * self.surface)
        )
        time /= self.gradient
        return medium.Rays(
            length_km=2.0 * radius * np.arcsin(chord / (2.0 * radius)),
            time_s=time,
            t_star_s=time / self.q,
            azimuth_rad=azimuth,
            takeoff_rad=np.arctan2(rise, along),
        )

    def site_gain(
        self,
        sources: Sources,
        station: medium.Station,
        frequency_hz: Vector,
    ) -> Matrix:
        speed = self.properties_at(sources)[0][:, None]
        quarter = 0.25 / frequency_hz
        inside = np.minimum(quarter, np.log(speed / self.surface) / self.gradient)
        depth = self.surface * np.expm1(self.gradient * inside) / self.gradient
        return np.sqrt(speed * quarter / (depth + speed * (quarter - inside)))


@dataclasses.dataclass(frozen=True)
class Turned:
    """A medium whose rays leave the source at another azimuth."""

    inner: medium.Medium
    angle_rad: float

    def properties_at(self, sources: Sources) -> tuple[Vector, Vector]:
        return self.inner.properties_at(sources)

    def trace(self, sources: Sources, station: medium.Station) -> medium.Rays:
        rays = self.inner.trace(sources, station)
        return dataclasses.replace(rays, azimuth_rad=rays.azimuth_rad + self.angle_rad)

    def site_gain(
        self,
        sources: Sources,
        station: medium.Station,
        frequency_hz: Vector,
    ) -> Matrix:
        return self.inner.site_gain(sources, station, frequency_hz)


def test_thin_layers_agree_with_a_continuous_medium() -> None:
    step = 0.02
    middle = np.arange(step / 2, 30.0, step)
    ones = np.ones_like(middle)
    layers = medium.Layers(step * ones, 2.0 + 0.1 * middle, 2.7 * ones, 200.0 * ones)
    ground = Gradient()
    # `Layers` has only rays that go up all the way, so no source is past the range at
    # which the circle leaves it horizontally.
    rupture = make_sources(
        longitude_deg=np.array([172.1, 172.0, 172.15]),
        latitude_deg=np.array([-43.5, -43.5, -43.45]),
        depth_km=np.array([15.01, 10.01, 3.01]),
    )
    frequency = np.geomspace(0.05, 50.0, 30)
    np.testing.assert_allclose(
        layers.properties_at(rupture), ground.properties_at(rupture), rtol=1e-9
    )
    for name, column in vars(ground.trace(rupture, STATION)).items():
        found = getattr(layers.trace(rupture, STATION), name)
        np.testing.assert_allclose(found, column, rtol=2e-3, err_msg=name)
    np.testing.assert_allclose(
        layers.site_gain(rupture, STATION, frequency),
        ground.site_gain(rupture, STATION, frequency),
        rtol=2e-3,
    )
    expected = simulate(make_sources(depth_km=10.01), ground=ground)
    found = simulate(make_sources(depth_km=10.01), ground=layers)
    np.testing.assert_allclose(found, expected, atol=0.01 * np.abs(expected).max())


def test_radiation_uses_the_direction_of_the_ray() -> None:
    # Turn the fault and the rays by half a circle, and nothing changes. At any other angle
    # the shares of the east and north components change.
    rupture = make_sources()
    turned = make_sources(strike_deg=220.0)
    ground = Turned(CRUST, np.pi)
    expected = simulate(rupture, ground=CRUST)
    np.testing.assert_allclose(simulate(turned, ground=ground), expected, atol=1e-9)
    assert not np.allclose(simulate(rupture, ground=ground), expected, rtol=0.01)


# --- Energy ---------------------------------------------------------------------------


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
                c0=2.0,
                c_alpha=0.1,
            )
            for seed in range(seeds)
        ]
    )
    frequency = np.fft.rfftfreq(records.shape[-1], dt)
    power = (np.abs(dt * np.fft.rfft(records)) ** 2).mean(axis=0)

    rays = CRUST.trace(rupture, station)
    moment, stress = 1e24, 50.0 * 1e21 * 2.0**3
    corner = 2.0 * (0.8 * 3.3) / (np.pi * 2.0) / np.sqrt(moment / stress)
    gain = np.append(0.0, medium._site_gain(CRUST, 4, frequency[1:]))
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
        * radiation._radiation(rupture, rays.azimuth_rad, rays.takeoff_rad).T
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
        power(make_sources(**{k: v[i] for k, v in alone.items()}), range(400))
        for i in range(4)
    ]
    total = power(make_sources(**whole), range(1000, 1400))
    expected = np.sum(parts, axis=0)
    loud = expected > 0.01 * expected.max(axis=1, keepdims=True)
    np.testing.assert_allclose(total[loud], expected[loud], rtol=0.15)
    # 400 records leave up to 2.2% of scatter in each of these sums.
    np.testing.assert_allclose(total.sum(1), expected.sum(1), rtol=0.08)


# --- Time -----------------------------------------------------------------------------


@settings(max_examples=20, deadline=None)
@given(
    layers=crusts(),
    depth=st.floats(1.0, 30.0),
    moment=st.floats(1e16, 1e18),
    wait=st.floats(0.0, 10.0),
)
@example(layers=CRUST, depth=10.0, moment=1e17, wait=5.0)
def test_energy_arrives_with_the_wave_and_lasts_as_long_as_the_window(
    layers: medium.Layers, depth: float, moment: float, wait: float
) -> None:
    # The window starts a fifth of its length T before the wave arrives. Its square is a
    # gamma distribution, with b = 1.253 in t^b, and so a mean of 0.2 T (2b + 1) / 2b. The
    # filters are symmetric in time, so they do not move the mean. This holds only for a
    # window that is all inside the record, so put it there.
    rupture = make_sources(depth_km=depth, moment_n_m=moment)
    distance, _ = medium._geodesic(rupture, STATION)
    travel = layers.trace(rupture, STATION).time_s[0]
    speed, _ = layers.properties_at(rupture)
    _, corner = sources._brune(rupture, speed, c0=2.0, c_alpha=0.1)
    path = duration.BOORE_THOMPSON_2014(np.hypot(distance, depth))
    length = 2.12 * (1.0 / corner[0] + path[0])
    onset = 0.2 * length + wait
    late = dataclasses.replace(rupture, rupture_time_s=np.array([onset]))

    dt = length / 400
    records = np.stack(
        [
            simulate(
                late, seed, layers, dt_s=dt, duration_s=onset + travel + 2 * length
            )
            for seed in range(60)
        ]
    )
    power = np.square(records).reshape(-1, records.shape[-1])
    time = np.arange(power.shape[1]) * dt
    mean = (power.mean(0) * time).sum() / power.mean(0).sum()
    arrival = onset + travel
    expected = arrival - 0.2 * length + 0.2 * length * (1.0 + 1.0 / (2.0 * 1.253))
    # The standard error of a ratio of sums over independent records.
    error = (power * (time - mean)).sum(1).std() / power.sum(1).mean()
    assert abs(mean - expected) < 5 * error / np.sqrt(len(power)) + 0.01 * length


def test_a_source_that_arrives_after_the_record_adds_nothing() -> None:
    assert not simulate(make_sources(rupture_time_s=500.0)).any()


@settings(max_examples=30, deadline=None)
@given(
    periods=st.floats(5.0, 20.0),
    part=st.floats(0.5, 0.9),
    moment=st.floats(1e16, 1e18),
    seed=st.integers(0, 2**32),
)
@example(periods=5.0, part=0.5, moment=1e18, seed=0)
def test_the_end_of_a_record_does_not_ring_round_into_its_start(
    periods: float, part: float, moment: float, seed: int
) -> None:
    # Cut the record in the middle of the shaking. The Fourier transform treats the record
    # as periodic, so without a gap its end would sound in its start. The filters die away
    # as exp(-2 pi f_c t), so this holds for a record of at least five corner periods. The
    # gap of a tenth is then half a period.
    rupture = make_sources(moment_n_m=moment)
    travel = CRUST.trace(rupture, STATION).time_s[0]
    _, corner = sources._brune(rupture, np.array(3.3), c0=2.0, c_alpha=0.1)
    path = duration.BOORE_THOMPSON_2014(np.array([24.0]))  # not less than the distance
    duration_s = max(periods / corner[0], 2.0 * travel)  # so that the wave arrives
    lead = 0.2 * 2.12 * (1.0 / corner[0] + path[0])
    late = make_sources(
        moment_n_m=moment, rupture_time_s=part * duration_s + lead - travel
    )
    record = simulate(late, seed, duration_s=duration_s)
    before = record[:, : round(0.05 * duration_s / 0.01)]
    assert np.abs(before).max() < 0.01 * np.abs(record).max()


# --- The record -----------------------------------------------------------------------


@settings(max_examples=50, deadline=None)
@given(samples=st.integers(1, 8000), dt=st.floats(0.001, 0.05))
@example(samples=7500, dt=0.004)  # lost its last sample to truncation in the port (#32)
@example(samples=4000, dt=0.01)
def test_the_record_has_every_sample_asked_for(samples: int, dt: float) -> None:
    record = simulate(make_sources(), duration_s=samples * dt, dt_s=dt)
    assert record.shape == (3, samples)
    assert np.isfinite(record).all()


@settings(max_examples=30, deadline=None)
@given(
    layers=crusts(),
    seed=st.integers(0, 2**64 - 1),
    other=st.integers(0, 2**64 - 1),
)
@example(layers=CRUST, seed=1, other=2)
def test_the_seed_fixes_the_record(
    layers: medium.Layers, seed: int, other: int
) -> None:
    rupture = make_sources(moment_n_m=np.array([1e17, 3e17]))
    # Long enough for the wave to arrive, as records of nothing are all the same.
    duration_s = layers.trace(rupture, STATION).time_s.max() + 10.0
    record = simulate(rupture, seed, layers, duration_s=duration_s)
    again = simulate(rupture, seed, layers, duration_s=duration_s)
    np.testing.assert_array_equal(again, record)
    changed = simulate(rupture, other, layers, duration_s=duration_s)
    same = np.array_equal(changed, record)
    assert same == (seed == other)


@settings(max_examples=30, deadline=None)
@given(layers=crusts(), scale=st.floats(0.01, 100.0), seed=st.integers(0, 2**32))
@example(layers=CRUST, scale=2.0, seed=0)
def test_motion_is_proportional_to_moment_and_stress_together(
    layers: medium.Layers, scale: float, seed: int
) -> None:
    # Slip and stress grow together in an elastic Earth of fixed geometry, so the corner
    # stays and the whole record scales.
    moment, stress = np.array([1e17, 3e17]), np.array([50.0, 80.0])
    weak = make_sources(moment_n_m=moment, stress_drop_bars=stress)
    strong = make_sources(moment_n_m=scale * moment, stress_drop_bars=scale * stress)
    duration_s = layers.trace(weak, STATION).time_s.max() + 10.0
    expected = scale * simulate(weak, seed, layers, duration_s=duration_s)
    found = simulate(strong, seed, layers, duration_s=duration_s)
    np.testing.assert_allclose(found, expected, atol=1e-6 * np.abs(expected).max())


def test_a_record_shorter_than_a_sample_is_refused() -> None:
    with pytest.raises(ValueError, match="duration_s"):
        simulate(make_sources(), duration_s=0.004, dt_s=0.01)
