"""Stochastic high-frequency ground motion: the whole method in numpy.

A rupture is a cloud of point sources. Each one radiates windowed Gaussian noise, shaped
by a Brune source spectrum and filtered by the path and the site (Boore 1983). The record
is their sum, each arriving at its own time (Graves & Pitarka 2010). For source i:

    A_i(f) = R_i * C_i * L_i (2 pi f)^2 / (1 + (f/f_i)^2)      source
             * exp(-pi t*_i f^(1-x)) / r_i                     path
             * exp(-pi kappa f) * G_i(f)                       site

Positions are WGS84 longitude and latitude, and depth in kilometres, positive down.
Angles are degrees, bearings clockwise from true north. Records are cm/s^2.
"""

import dataclasses
import math

import numpy as np
import pyproj

COMPONENTS = ("090", "000", "ver")
WGS84 = pyproj.Geod(ellps="WGS84")

KM = 1.0e5  # cm
NEWTON_METRE = 1.0e7  # dyn cm
BAR_KM3 = 1.0e21  # dyn cm

FREE_SURFACE = 2.0
WINDOW_FACTOR = 2.12  # window length over the duration of strong shaking, Boore (1983)
PEAK = 0.2  # where the window peaks, as a fraction of its length
END = 0.05  # its height at that length, as a fraction of the peak
CONE = np.radians(45.0)  # half-width of the horizontals' radiation average, G&P (2010)
VERTICAL_CONE = np.radians(40.0)

TOLERANCE = 1e-4  # smallest singular value kept of the sources' spectra, relative
WINDOW_STEPS = 100  # times the noise's covariance is worked out in the shortest window

# --- Inputs ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Layers:
    """A 1-D medium, top down. The last layer is a half-space: its thickness is unused."""

    thickness_km: np.ndarray
    vs_km_s: np.ndarray
    density_g_cm3: np.ndarray
    qs: np.ndarray

    @property
    def top_km(self) -> np.ndarray:
        """Depth to the top of each layer."""
        return np.concatenate([[0.0], np.cumsum(self.thickness_km[:-1])])

    def index(self, depth_km: np.ndarray) -> np.ndarray:
        """The layer each depth lies in: on an interface, the one a ray up leaves through."""
        return np.searchsorted(self.top_km, depth_km, side="left") - 1


@dataclasses.dataclass(frozen=True)
class Sources:
    """The rupture as point sources: one array entry each, in any order."""

    longitude_deg: np.ndarray
    latitude_deg: np.ndarray
    depth_km: np.ndarray
    area_km2: np.ndarray
    strike_deg: np.ndarray
    dip_deg: np.ndarray
    rake_deg: np.ndarray
    moment_n_m: np.ndarray
    rupture_time_s: np.ndarray
    rupture_speed_km_s: np.ndarray
    stress_drop_bars: np.ndarray


@dataclasses.dataclass(frozen=True)
class Station:
    """A receiver at the surface, with the attenuation that varies from site to site."""

    longitude_deg: float
    latitude_deg: float
    kappa_s: float
    q_exponent: float


@dataclasses.dataclass(frozen=True)
class PathDuration:
    """Duration against distance: linear between knots, and `tail_s_km` past the last."""

    distance_km: tuple[float, ...]
    duration_s: tuple[float, ...]
    tail_s_km: float

    def __call__(self, distance_km: np.ndarray) -> np.ndarray:
        """Path duration at each distance, in seconds."""
        beyond = np.maximum(distance_km - self.distance_km[-1], 0.0)
        within = np.interp(distance_km, self.distance_km, self.duration_s)
        return within + self.tail_s_km * beyond


GRAVES_PITARKA_2010 = PathDuration((0.0,), (0.0,), 0.063)
BOORE_THOMPSON_2014 = PathDuration(
    (0.0, 7.0, 45.0, 125.0, 175.0, 270.0), (0.0, 2.4, 8.4, 10.9, 17.4, 34.2), 0.156
)
BOORE_THOMPSON_2015 = PathDuration(
    (0.0, 15.0, 35.0, 50.0, 125.0, 200.0, 392.0, 600.0),
    (0.0, 2.6, 17.5, 25.1, 25.1, 28.5, 46.0, 69.1),
    0.111,
)

# --- Source ---------------------------------------------------------------------------


def corner_scale(
    dip_deg: np.ndarray, rake_deg: np.ndarray, c_alpha: float
) -> np.ndarray:
    """alpha_T, Graves & Pitarka (2015) eq. 3: shallow thrusts have higher corners."""
    dip = np.clip((90.0 - dip_deg) / 45.0, 0.0, 1.0)
    rake = np.clip(1.0 - np.abs((rake_deg + 180.0) % 360.0 - 270.0) / 90.0, 0.0, 1.0)
    return 1.0 / (1.0 + dip * rake * c_alpha)


def brune(sources: Sources, c0: float, c_alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Each source's spectrum, as a long-period moment (dyn cm) and a corner (Hz).

    G&P (2010) eq. 12 multiplies a subfault's spectrum by Frankel's factor. The product is
    one Brune spectrum, which two limits fix. At long periods the sources add in
    quadrature, since their phases are independent, so moment m_i counts as
    m_i sqrt(A / a_i): N equal sources then sum to the whole moment. At short periods the
    level is stress * a^(3/2) * f_ci^2, scaled by slip over mean slip.
    """
    area = sources.area_km2
    share = area / area.sum()
    moment = sources.moment_n_m * NEWTON_METRE
    scale = corner_scale(sources.dip_deg, sources.rake_deg, c_alpha)
    corner = c0 * sources.rupture_speed_km_s / (scale * np.pi * np.sqrt(area))
    stress_moment = sources.stress_drop_bars * BAR_KM3 * area**1.5
    frankel = moment.sum() * np.sqrt(share) / stress_moment
    return moment / np.sqrt(share), corner / np.sqrt(frankel)


# --- Path -----------------------------------------------------------------------------


def geodesic(sources: Sources, station: Station) -> tuple[np.ndarray, np.ndarray]:
    """Distance (km) and azimuth (radians) from each source to the station."""
    source = sources.longitude_deg, sources.latitude_deg
    site = station.longitude_deg, station.latitude_deg
    ends = np.broadcast_arrays(*source, *site)
    azimuth, _, metres = WGS84.inv(ends[0], ends[1], ends[2], ends[3])
    return metres / 1000.0, np.radians(azimuth)


@dataclasses.dataclass(frozen=True)
class Rays:
    """The direct ray from each source."""

    length_km: np.ndarray
    time_s: np.ndarray
    t_star_s: np.ndarray
    takeoff_rad: np.ndarray  # from straight down


def trace(layers: Layers, depth_km: np.ndarray, range_km: np.ndarray) -> Rays:
    """Shoot the direct S ray from each depth to a receiver `range_km` away.

    The unknown is q, the tangent of the ray's angle in the fastest layer it crosses. In
    a layer slower by a ratio r the tangent is r q / sqrt(1 + (1 - r^2) q^2), so the range
    is increasing and concave in q. Newton's method started left of the root climbs to it
    without overshooting, and no layer can ever be post-critical.
    """
    thickness = np.append(layers.thickness_km[:-1], np.inf)
    legs = np.clip(depth_km[:, None] - layers.top_km, 0.0, thickness)
    crossed_speed = np.where(legs > 0.0, layers.vs_km_s, 0.0)
    fastest = crossed_speed.max(axis=1, keepdims=True)
    ratio = crossed_speed / fastest

    q = (range_km / depth_km)[:, None]
    for _ in range(100):
        stretch = 1.0 / np.sqrt(1.0 + (1.0 - ratio**2) * q**2)
        miss = range_km[:, None] - (legs * ratio * stretch).sum(1, keepdims=True) * q
        if np.all(np.abs(miss) < 1.0e-6):
            break
        q = q + miss / (legs * ratio * stretch**3).sum(1, keepdims=True)

    lengths = legs * np.sqrt(1.0 + (ratio * stretch * q) ** 2)
    slowness = (q / np.sqrt(1.0 + q**2) / fastest)[:, 0]
    source_speed = layers.vs_km_s[layers.index(depth_km)]
    return Rays(
        length_km=lengths.sum(1),
        time_s=(lengths / layers.vs_km_s).sum(1),
        t_star_s=(lengths / (layers.vs_km_s * layers.qs)).sum(1),
        takeoff_rad=np.pi - np.arcsin(np.minimum(slowness * source_speed, 1.0)),
    )


# --- Radiation ------------------------------------------------------------------------


def moment_tensor(strike: np.ndarray, dip: np.ndarray, rake: np.ndarray) -> np.ndarray:
    """Unit double couple in (north, east, down), flattened to nine entries."""
    cs, ss, cd, sd = np.cos(strike), np.sin(strike), np.cos(dip), np.sin(dip)
    cr, sr = np.cos(rake), np.sin(rake)
    normal = np.stack([-sd * ss, sd * cs, -cd], -1)
    slip = np.stack([cr * cs + sr * cd * ss, cr * ss - sr * cd * cs, -sr * sd], -1)
    couple = normal[..., :, None] * slip[..., None, :]
    return (couple + couple.swapaxes(-1, -2)).reshape(*couple.shape[:-2], 9)


def shear_projection(azimuth: np.ndarray, takeoff: np.ndarray) -> np.ndarray:
    """Rows (SV, SH) that dot with a moment tensor to give the radiation coefficients."""
    ca, sa, ct, st = np.cos(azimuth), np.sin(azimuth), np.cos(takeoff), np.sin(takeoff)
    ray = np.stack([st * ca, st * sa, ct], -1)
    sv = np.stack([ct * ca, ct * sa, -st], -1)
    sh = np.stack([-sa, ca, np.zeros_like(sa)], -1)
    motion = np.stack([sv, sh], -2)[..., :, None] * ray[..., None, None, :]
    return motion.reshape(*motion.shape[:-2], 9)


def radiation(sources: Sources, azimuth: np.ndarray, takeoff: np.ndarray) -> np.ndarray:
    """Conically averaged radiation of every source, (n_source, component).

    A horizontal takes the root mean square over +-45 degrees in strike, dip, rake,
    azimuth and take-off (G&P 2010, eq. 11). Radiation is linear in the moment tensor, so
    the mean square is a contraction of two second moments: one of the mechanism, one of
    the direction. Both are trigonometric polynomials, which Gauss-Legendre nodes sum to
    five digits. The vertical is half the mean |SV sin(takeoff)| over all azimuths and
    the upgoing part of a +-40 degree cone.
    """
    node, weight = np.polynomial.legendre.leggauss(5)
    node, weight = CONE * node, weight / 2.0
    angles = np.radians([sources.strike_deg, sources.dip_deg, sources.rake_deg])
    strike, dip, rake = angles[..., None]
    ds, dd, dr = (grid.ravel() for grid in np.meshgrid(node, node, node))
    tensors = moment_tensor(strike + ds, dip + dd, rake + dr)
    cube = np.einsum("i,j,k", weight, weight, weight).ravel()
    mechanism = np.einsum("k,nki,nkj->nij", cube, tensors, tensors, optimize=True)

    da, dt = (grid.ravel() for grid in np.meshgrid(node, node))
    az = azimuth[:, None] + da
    sv, sh = np.moveaxis(shear_projection(az, takeoff[:, None] + dt), -2, 0)
    cos, sin = np.cos(az)[..., None], np.sin(az)[..., None]
    pair = np.stack([sv * sin + sh * cos, sv * cos - sh * sin], 1)
    both = np.kron(weight, weight)
    square = np.einsum(
        "k,ncki,nij,nckj->nc", both, pair, mechanism, pair, optimize=True
    )

    middle = (np.arange(24) + 0.5) / 24
    low = np.cos(np.maximum(takeoff - VERTICAL_CONE, np.pi / 2))[:, None]
    high = np.cos(np.minimum(takeoff + VERTICAL_CONE, np.pi))[:, None]
    cone = np.arccos(low + (high - low) * middle)[:, :, None]
    # SV = sin(2 takeoff) / 2 * upright(azimuth) + cos(2 takeoff) * oblique(azimuth)
    compass = np.stack([np.cos(2 * np.pi * middle), np.sin(2 * np.pi * middle)])
    tensor = moment_tensor(strike, dip, rake).reshape(-1, 3, 3)
    upright = np.einsum("ia,nij,ja->na", compass, tensor[:, :2, :2], compass)
    upright = (upright - tensor[:, 2, 2:])[:, None]
    oblique = (tensor[:, 2, :2] @ compass)[:, None]
    lobes = np.sin(2 * cone) / 2 * upright + np.cos(2 * cone) * oblique
    vertical = np.abs(lobes * np.sin(cone)).mean(axis=(1, 2)) / 2.0
    return np.column_stack([np.sqrt(square), vertical])


# --- Site -----------------------------------------------------------------------------


def site_gain(layers: Layers, bottom: int, frequency_hz: np.ndarray) -> np.ndarray:
    """Quarter-wavelength amplification between a source's layer and the surface.

    Boore & Joyner (1997): the impedance contrast between the source and the average over
    the depth an S wave covers in a quarter period. The source's layer runs on for ever.
    """
    quarter = 0.25 / frequency_hz
    speed = layers.vs_km_s[: bottom + 1]
    density = layers.density_g_cm3[: bottom + 1]
    time = np.append(layers.thickness_km[:bottom] / speed[:-1], quarter.max())
    knots = np.append(0.0, np.cumsum(time))
    mean_speed, mean_density = (
        np.interp(quarter, knots, np.append(0.0, np.cumsum(time * value))) / quarter
        for value in (speed, density)
    )
    return np.sqrt(speed[-1] * density[-1] / (mean_speed * mean_density))


# --- Synthesis ------------------------------------------------------------------------


def window(time_s: np.ndarray, length_s: float | np.ndarray) -> np.ndarray:
    """Saragoni & Hart (1974) envelope with unit energy, Boore (1983) eqs. 7 to 11."""
    b = -PEAK * math.log(END) / (1.0 + PEAK * (math.log(PEAK) - 1.0))
    c = b / (PEAK * length_s)
    scale = np.sqrt((2.0 * c) ** (2.0 * b + 1.0) / math.gamma(2.0 * b + 1.0))
    time_s = np.maximum(time_s, 0.0)
    return scale * time_s**b * np.exp(-c * time_s)


def low_rank(
    spectra: np.ndarray, coarse_hz: np.ndarray, frequency_hz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weights (source, k) and spectra (k, frequency) whose product is every spectrum.

    The sources differ only in corner, attenuation and layer, so a few spectra span
    thousands. Both sides are scaled to a unit mean square first, which makes the error
    relative: a faint source is fitted as well as a strong one.
    """
    level = np.sqrt((spectra**2).mean(0))
    size = np.sqrt(((spectra / level) ** 2).mean(1, keepdims=True))
    left, value, right = np.linalg.svd(spectra / level / size, full_matrices=False)
    rank = np.count_nonzero(value > TOLERANCE * value[0])
    left, value, right = left[:, :rank], value[:rank], right[:rank]
    # A singular vector's sign is arbitrary. Fixing it makes a seed give one record.
    peak = np.abs(right).argmax(1)[:, None]
    sign = np.sign(np.take_along_axis(right, peak, 1))
    x, grid = np.log(np.maximum(frequency_hz, coarse_hz[0])), np.log(coarse_hz)
    basis = np.stack([np.interp(x, grid, row) for row in right * sign])
    basis *= np.exp(np.interp(x, grid, np.log(level)))
    return size * left * value * sign.T, basis


def modulated_noise(
    covariance: np.ndarray, n_step: int, rng: np.random.Generator
) -> np.ndarray:
    """White Gaussian noise, (component, k, time), with a covariance that varies in time.

    `covariance` is (node, component, k, k), at nodes `n_step` samples apart. Its square
    root is interpolated between them.
    """
    value, vector = np.linalg.eigh(covariance)
    root = vector * np.sqrt(np.maximum(value, 0.0))[..., None, :] @ vector.mT
    n_node, n_component, k, _ = root.shape
    white = rng.standard_normal((n_node - 1, n_component, n_step, k))
    part = (np.arange(n_step) / n_step)[:, None]
    noise = ((1.0 - part) * white) @ root[:-1] + (part * white) @ root[1:]
    return noise.transpose(1, 3, 0, 2).reshape(n_component, k, -1)


def simulate(
    sources: Sources,
    layers: Layers,
    station: Station,
    path_duration: PathDuration,
    *,
    duration_s: float,
    dt_s: float,
    rng: np.random.Generator,
    c0: float = 2.1,
    c_alpha: float = 0.1,
) -> np.ndarray:
    """One station's record, (component, time), starting at the rupture's origin time.

    Every source is independent windowed noise through its own filter, so their sum is a
    Gaussian process. With each filter a mix of the same few, the noise into each of those
    is known by its covariance at each time, and only that is drawn.
    """
    slipped = sources.moment_n_m > 0.0
    sources = Sources(*(column[slipped] for column in vars(sources).values()))
    distance, azimuth = geodesic(sources, station)
    rays = trace(layers, sources.depth_km, distance)
    layer = layers.index(sources.depth_km)
    speed, density = layers.vs_km_s[layer], layers.density_g_cm3[layer]
    moment, corner = brune(sources, c0, c_alpha)
    spreading = 4.0 * np.pi * density * (speed * KM) ** 3 * rays.length_km * KM
    amplitude = radiation(sources, azimuth, rays.takeoff_rad)
    amplitude *= (FREE_SURFACE * moment / spreading)[:, None]

    slant = np.hypot(distance, sources.depth_km)
    length = WINDOW_FACTOR * (1.0 / corner + path_duration(slant))
    start = sources.rupture_time_s + rays.time_s - PEAK * length
    n_record = round(duration_s / dt_s)
    if start.min(initial=np.inf) >= duration_s:
        return np.zeros((3, n_record))

    # Room for windows that lead the origin time, and for the filters to ring.
    first = math.floor(start.min() / dt_s)
    last = min(n_record, math.ceil((start + 2.0 * length).max() / dt_s))
    n_lead = max(0, -first)
    n = 2 ** math.ceil(math.log2(n_lead + 1.1 * n_record))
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
    drawn = modulated_noise(covariance, n_step, rng)[..., : last - first]
    noise[..., n_lead + first : n_lead + last] = drawn

    spectrum = (basis * np.fft.rfft(noise)).sum(1) * (2.0 * np.pi * frequency) ** 2
    spectrum *= np.exp(-np.pi * station.kappa_s * frequency)
    record = np.fft.irfft(spectrum, n) / math.sqrt(dt_s)
    return record[:, n_lead : n_lead + n_record]
