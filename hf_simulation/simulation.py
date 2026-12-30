"""The simulation of the record at one station."""

import hashlib
import math
from collections.abc import Sequence

import numpy as np

from hf_simulation._checks import _checked
from hf_simulation.duration import PathDuration
from hf_simulation.medium import Medium, Station, _geodesic
from hf_simulation.radiation import _radiation
from hf_simulation.sources import Sources, _brune, _brune_shape
from hf_simulation.synthesis import (
    COARSE,
    PEAK,
    _covariance,
    _fast_length,
    _low_rank,
    _modulate,
    _window,
)
from hf_simulation.types import Matrix, SeedVector, Vector

COMPONENTS = ("090", "000", "ver")
"""The components of a record: east, north and vertical."""

KM = 1.0e5  # cm
FREE_SURFACE = 2.0
WINDOW_FACTOR = 2.12  # window length over the duration of strong shaking, Boore (1983)
WINDOW_STEPS = 100  # times the noise's covariance is worked out in the shortest window


def station_seeds(root_seed: int, station_names: Sequence[str]) -> SeedVector:
    """Calculate a seed for each station from its name.

    The seed of a station does not change when the list of stations changes.

    Parameters
    ----------
    root_seed : int
        Seed of the run, zero or more.
    station_names : Sequence of str
        Names of the stations.

    Returns
    -------
    SeedVector
        A `uint64` for each station. Use it with `np.random.default_rng`.
    """
    seeds = np.empty(len(station_names), np.uint64)
    for i, name in enumerate(station_names):
        digest = hashlib.blake2b(name.encode(), digest_size=8).digest()
        entropy = [root_seed, int.from_bytes(digest, "little")]
        seeds[i] = np.random.SeedSequence(entropy).generate_state(1, np.uint64)[0]
    return seeds


def _spectra(
    sources: Sources,
    medium: Medium,
    station: Station,
    corner_hz: Vector,
    t_star_s: Vector,
    frequency_hz: Vector,
) -> Matrix:
    """Calculate the part of the spectrum that differs between sources, (source, f).

    This is the source's shape, the loss on the path and the site gain.
    """
    loss = np.pi * t_star_s[:, None] * frequency_hz ** (1.0 - station.q_exponent)
    shape = _brune_shape(frequency_hz, corner_hz[:, None])
    return np.exp(-loss) * shape * medium.site_gain(sources, station, frequency_hz)


def simulate(
    sources: Sources,
    medium: Medium,
    station: Station,
    path_duration: PathDuration,
    *,
    duration_s: float,
    dt_s: float,
    rng: np.random.Generator,
    c0: float,
    c_alpha: float,
) -> Matrix:
    """Simulate the ground acceleration at one station.

    The record is a Gaussian process. The function calculates the covariance of the sum
    of all sources, and makes noise with that covariance.

    Parameters
    ----------
    sources : Sources
        The rupture.
    medium : Medium
        The model of the ground. `Layers` is the 1-D model.
    station : Station
        The station.
    path_duration : PathDuration
        Effect of distance on duration. Select the table for the tectonic region.
    duration_s : float
        Length of the record.
    dt_s : float
        Sample interval.
    rng : np.random.Generator
        Random generator for the noise. Use a different one for each station. See
        `station_seeds`.
    c0 : float
        Corner-frequency constant. The production value is 2.1. The value in Graves &
        Pitarka (2015) is 2.0.
    c_alpha : float
        Effect of the mechanism on the corner frequency. The production value is 0.1.
        Zero gives no effect.

    Returns
    -------
    Matrix
        Acceleration in cm/s^2, (component, time). The record starts at the origin time.
        See `COMPONENTS`.
    """
    _checked("duration_s", duration_s, above=0.0)
    _checked("dt_s", dt_s, above=0.0)
    sources = sources.where(sources.moment_n_m > 0.0)
    if sources.moment_n_m.size == 0:
        raise ValueError("moment_n_m is zero for every source")
    speed, density = medium.properties_at(sources)
    rays = medium.trace(sources, station)
    moment, corner = _brune(sources, speed, c0, c_alpha)
    spreading = 4.0 * np.pi * density * (speed * KM) ** 3 * rays.length_km * KM
    amplitude = _radiation(sources, rays.azimuth_rad, rays.takeoff_rad)
    amplitude *= (FREE_SURFACE * moment / spreading)[:, None]

    distance, _ = _geodesic(sources, station)
    slant = np.hypot(distance, sources.depth_km)
    length = WINDOW_FACTOR * (1.0 / corner + path_duration(slant))
    start = sources.rupture_time_s + rays.time_s - PEAK * length
    n_record = round(duration_s / dt_s)
    if n_record == 0:
        raise ValueError(f"duration_s is less than one sample of {dt_s} s")
    if start.min() >= duration_s:
        return np.zeros((3, n_record))

    # Multiplying by a spectrum is a circular convolution with its impulse response. That
    # response goes both ways in time and decays as exp(-2 pi f_i |t|). Without a gap, the
    # end of the record would ring round into its start, before the first wave, at up to a
    # third of the peak. A gap of a tenth of the record brings that below about
    # 1%. The windows that lead the origin time need room as well.
    first = math.floor(start.min() / dt_s)
    last = min(n_record, math.ceil((start + 2.0 * length).max() / dt_s))
    n = _fast_length(math.ceil(max(0, -first) + 1.1 * n_record))
    frequency = np.fft.rfftfreq(n, dt_s)
    coarse = np.geomspace(frequency[1], frequency[-1], COARSE)
    spectra = _spectra(sources, medium, station, corner, rays.t_star_s, coarse)
    weight, basis = _low_rank(spectra, coarse, frequency)

    n_step = max(1, int(length.min() / WINDOW_STEPS / dt_s))
    node = first + n_step * np.arange(math.ceil((last - first) / n_step) + 1)
    power = _window(node[:, None] * dt_s - start, length) ** 2
    covariance = _covariance(power, amplitude, weight)
    white = rng.standard_normal((len(node) - 1, 3, n_step, len(basis)))
    noise = np.zeros((3, len(basis), n))
    # The transform is circular, so what comes before the origin time wraps to the end.
    drawn = _modulate(white, covariance)[..., : last - first]
    noise[..., np.arange(first, last) % n] = drawn

    spectrum = (basis * np.fft.rfft(noise)).sum(1) * (2.0 * np.pi * frequency) ** 2
    spectrum *= np.exp(-np.pi * station.kappa_s * frequency)
    record = np.fft.irfft(spectrum, n) / math.sqrt(dt_s)
    return record[:, :n_record]
