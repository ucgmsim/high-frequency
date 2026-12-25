"""The simulation of the record at one station."""

import hashlib
import math
from collections.abc import Sequence

import numpy as np

from hf_simulation._checks import _checked
from hf_simulation.duration import PathDuration
from hf_simulation.medium import Layers, Station, _geodesic, _site_gain, _trace
from hf_simulation.radiation import _radiation
from hf_simulation.sources import Sources, _brune
from hf_simulation.synthesis import (
    PEAK,
    _fast_length,
    _low_rank,
    _modulated_noise,
    _window,
)

COMPONENTS = ("090", "000", "ver")
"""The components of a record: east, north and vertical."""

KM = 1.0e5  # cm
FREE_SURFACE = 2.0
WINDOW_FACTOR = 2.12  # window length over the duration of strong shaking, Boore (1983)
WINDOW_STEPS = 100  # times the noise's covariance is worked out in the shortest window


def station_seeds(root_seed: int, station_names: Sequence[str]) -> np.ndarray:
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
    np.ndarray
        A `uint64` for each station. Use it with `np.random.default_rng`.
    """
    seeds = np.empty(len(station_names), np.uint64)
    for i, name in enumerate(station_names):
        digest = hashlib.blake2b(name.encode(), digest_size=8).digest()
        entropy = [root_seed, int.from_bytes(digest, "little")]
        seeds[i] = np.random.SeedSequence(entropy).generate_state(1, np.uint64)[0]
    return seeds


def simulate(
    sources: Sources,
    layers: Layers,
    station: Station,
    path_duration: PathDuration,
    *,
    duration_s: float,
    dt_s: float,
    rng: np.random.Generator,
    c0: float,
    c_alpha: float = 0.1,
) -> np.ndarray:
    """Simulate the ground acceleration at one station.

    The record is a Gaussian process. The function calculates the covariance of the sum
    of all sources, and makes noise with that covariance.

    Parameters
    ----------
    sources : Sources
        The rupture.
    layers : Layers
        The layers of the ground.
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
    c_alpha : float, optional
        Effect of the mechanism on the corner frequency. Default: 0.1, the production
        value.

    Returns
    -------
    np.ndarray
        Acceleration in cm/s^2, (component, time). The record starts at the origin time.
        See `COMPONENTS`.
    """
    _checked("duration_s", duration_s, above=0.0)
    _checked("dt_s", dt_s, above=0.0)
    sources = sources.where(sources.moment_n_m > 0.0)
    if sources.moment_n_m.size == 0:
        raise ValueError("moment_n_m is zero for every source")
    distance, azimuth = _geodesic(sources, station)
    rays = _trace(layers, sources.depth_km, distance)
    layer = layers.index(sources.depth_km)
    speed, density = layers.vs_km_s[layer], layers.density_g_cm3[layer]
    moment, corner = _brune(sources, speed, c0, c_alpha)
    spreading = 4.0 * np.pi * density * (speed * KM) ** 3 * rays.length_km * KM
    amplitude = _radiation(sources, azimuth, rays.takeoff_rad)
    amplitude *= (FREE_SURFACE * moment / spreading)[:, None]

    slant = np.hypot(distance, sources.depth_km)
    length = WINDOW_FACTOR * (1.0 / corner + path_duration(slant))
    start = sources.rupture_time_s + rays.time_s - PEAK * length
    n_record = round(duration_s / dt_s)
    if start.min() >= duration_s:
        return np.zeros((3, n_record))

    # Room for windows that lead the origin time, and for the filters to ring.
    first = math.floor(start.min() / dt_s)
    last = min(n_record, math.ceil((start + 2.0 * length).max() / dt_s))
    n = _fast_length(math.ceil(max(0, -first) + 1.1 * n_record))
    frequency = np.fft.rfftfreq(n, dt_s)
    coarse = np.geomspace(frequency[1], frequency[-1], 300)
    attenuated = np.pi * rays.t_star_s[:, None] * coarse ** (1.0 - station.q_exponent)
    spectra = np.exp(-attenuated)
    spectra /= 1.0 + (coarse / corner[:, None]) ** 2
    for k in np.unique(layer):
        spectra[layer == k] *= _site_gain(layers, k, coarse)
    weight, basis = _low_rank(spectra, coarse, frequency)

    n_step = max(1, int(length.min() / WINDOW_STEPS / dt_s))
    node = first + n_step * np.arange(math.ceil((last - first) / n_step) + 1)
    power = _window(node[:, None] * dt_s - start, length) ** 2
    products = np.einsum("nc,nk,nl->nckl", amplitude**2, weight, weight)
    covariance = np.tensordot(power, products, 1)
    noise = np.zeros((3, len(basis), n))
    # The transform is circular, so what comes before the origin time wraps to the end.
    drawn = _modulated_noise(covariance, n_step, rng)[..., : last - first]
    noise[..., np.arange(first, last) % n] = drawn

    spectrum = (basis * np.fft.rfft(noise)).sum(1) * (2.0 * np.pi * frequency) ** 2
    spectrum *= np.exp(-np.pi * station.kappa_s * frequency)
    record = np.fft.irfft(spectrum, n) / math.sqrt(dt_s)
    return record[:, :n_record]
