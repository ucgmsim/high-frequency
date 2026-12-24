"""The simulation: one station's record of a whole rupture."""

import hashlib
import math
from collections.abc import Sequence

import numpy as np
from scipy.fft import next_fast_len

from hf_simulation._checks import checked
from hf_simulation.duration import PathDuration
from hf_simulation.medium import Layers, Station, geodesic, site_gain, trace
from hf_simulation.radiation import radiation
from hf_simulation.sources import Sources, brune
from hf_simulation.synthesis import PEAK, low_rank, modulated_noise, window

COMPONENTS = ("090", "000", "ver")
"""The components of a record, in order: east, north and vertical."""

KM = 1.0e5  # cm
FREE_SURFACE = 2.0
WINDOW_FACTOR = 2.12  # window length over the duration of strong shaking, Boore (1983)
WINDOW_STEPS = 100  # times the noise's covariance is worked out in the shortest window


def station_seeds(root_seed: int, station_names: Sequence[str]) -> np.ndarray:
    """Give every station a seed that depends on its name, not its place in the list.

    Stations can then be reordered, added or simulated in parts without changing any
    record.

    Parameters
    ----------
    root_seed : int
        The run's seed. Not negative.
    station_names : Sequence of str
        Names of the stations.

    Returns
    -------
    np.ndarray
        A `uint64` for each station, for `np.random.default_rng`.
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
    c0: float = 2.0,
    c_alpha: float = 0.1,
) -> np.ndarray:
    """Simulate the ground acceleration at one station.

    Every source is independent windowed noise through its own filter, so their sum is a
    Gaussian process. With each filter a mix of the same few, the noise into each of those
    is known by its covariance at each time, and only that is drawn.

    Parameters
    ----------
    sources : Sources
        The rupture.
    layers : Layers
        The medium.
    station : Station
        The receiver.
    path_duration : PathDuration
        How duration grows with distance. Choose one for the tectonic setting.
    duration_s : float
        Length of the record.
    dt_s : float
        Sample interval.
    rng : np.random.Generator
        Source of the noise. Give each station its own: see `station_seeds`.
    c0 : float, optional
        Corner-frequency constant. Default 2.0, from Graves & Pitarka (2015). The 2010
        paper and New Zealand production use 2.1.
    c_alpha : float, optional
        How much higher the corners of shallow-dipping thrusts are. Default 0.1, as
        production uses.

    Returns
    -------
    np.ndarray
        Acceleration in cm/s^2, (component, time), from the origin time. The components
        are `COMPONENTS`.
    """
    checked("duration_s", duration_s, above=0.0)
    checked("dt_s", dt_s, above=0.0)
    sources = sources.where(sources.moment_n_m > 0.0)
    if sources.moment_n_m.size == 0:
        raise ValueError("moment_n_m is zero for every source")
    distance, azimuth = geodesic(sources, station)
    rays = trace(layers, sources.depth_km, distance)
    layer = layers.index(sources.depth_km)
    speed, density = layers.vs_km_s[layer], layers.density_g_cm3[layer]
    moment, corner = brune(sources, speed, c0, c_alpha)
    spreading = 4.0 * np.pi * density * (speed * KM) ** 3 * rays.length_km * KM
    amplitude = radiation(sources, azimuth, rays.takeoff_rad)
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
    n = next_fast_len(math.ceil(max(0, -first) + 1.1 * n_record), real=True)
    frequency = np.fft.rfftfreq(n, dt_s)
    coarse = np.geomspace(frequency[1], frequency[-1], 300)
    attenuated = np.pi * rays.t_star_s[:, None] * coarse ** (1.0 - station.q_exponent)
    spectra = np.exp(-attenuated)
    spectra /= 1.0 + (coarse / corner[:, None]) ** 2
    for k in np.unique(layer):
        spectra[layer == k] *= site_gain(layers, k, coarse)
    weight, basis = low_rank(spectra, coarse, frequency)

    n_step = max(1, int(length.min() / WINDOW_STEPS / dt_s))
    node = first + n_step * np.arange(math.ceil((last - first) / n_step) + 1)
    power = window(node[:, None] * dt_s - start, length) ** 2
    products = np.einsum("nc,nk,nl->nckl", amplitude**2, weight, weight)
    covariance = np.tensordot(power, products, 1)
    noise = np.zeros((3, len(basis), n))
    # The transform is circular, so what comes before the origin time wraps to the end.
    drawn = modulated_noise(covariance, n_step, rng)[..., : last - first]
    noise[..., np.arange(first, last) % n] = drawn

    spectrum = (basis * np.fft.rfft(noise)).sum(1) * (2.0 * np.pi * frequency) ** 2
    spectrum *= np.exp(-np.pi * station.kappa_s * frequency)
    record = np.fft.irfft(spectrum, n) / math.sqrt(dt_s)
    return record[:, :n_record]
