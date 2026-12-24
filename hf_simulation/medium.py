"""The ground between the rupture and a station: rays, attenuation and site gain."""

import dataclasses

import numpy as np
import pyproj

from hf_simulation._checks import checked
from hf_simulation.sources import Sources

__all__ = ["Layers", "Station"]

WGS84 = pyproj.Geod(ellps="WGS84")


@dataclasses.dataclass(frozen=True)
class Layers:
    """A 1-D medium, from the surface down. The last layer is a half-space.

    Parameters
    ----------
    thickness_km : np.ndarray
        Thickness of each layer. The last is unused, and can be anything.
    vs_km_s : np.ndarray
        Shear-wave speed.
    density_g_cm3 : np.ndarray
        Density.
    qs : np.ndarray
        Shear-wave quality factor at 1 Hz, Q0 in Q(f) = Q0 f^x.
    """

    thickness_km: np.ndarray
    vs_km_s: np.ndarray
    density_g_cm3: np.ndarray
    qs: np.ndarray

    def __post_init__(self) -> None:
        """Check the layers, and make the half-space's thickness infinite."""
        thickness = np.array(self.thickness_km, dtype=float)
        thickness[-1:] = 1.0
        columns = vars(self) | {"thickness_km": thickness}
        for name, values in columns.items():
            object.__setattr__(self, name, checked(name, values, positive=True))
        shapes = {np.shape(column) for column in vars(self).values()}
        if shapes != {(thickness.size,)} or thickness.size == 0:
            raise ValueError("Layers needs one value of each property per layer")
        thickness[-1:] = np.inf

    @property
    def top_km(self) -> np.ndarray:
        """np.ndarray: Depth to the top of each layer."""
        return np.concatenate([[0.0], np.cumsum(self.thickness_km[:-1])])

    def index(self, depth_km: np.ndarray) -> np.ndarray:
        """Find the layer each depth lies in.

        Parameters
        ----------
        depth_km : np.ndarray
            Depths below the surface.

        Returns
        -------
        np.ndarray
            Layer indices. A depth on an interface belongs to the layer above it, which is
            the one a ray going up leaves through.
        """
        return np.searchsorted(self.top_km, depth_km, side="left") - 1


@dataclasses.dataclass(frozen=True)
class Station:
    """A receiver at the surface, with the attenuation that varies from site to site.

    Parameters
    ----------
    longitude_deg : float
        WGS84 longitude.
    latitude_deg : float
        WGS84 latitude.
    kappa_s : float
        Near-surface attenuation, Anderson & Hough (1984). New Zealand production uses
        0.045 s.
    q_exponent : float
        The x in Q(f) = Q0 f^x. New Zealand production uses 0.6.
    """

    longitude_deg: float
    latitude_deg: float
    kappa_s: float
    q_exponent: float

    def __post_init__(self) -> None:
        """Check the values."""
        checked("longitude_deg", self.longitude_deg)
        checked("latitude_deg", self.latitude_deg, limit=90.0)
        checked("q_exponent", self.q_exponent)
        if checked("kappa_s", self.kappa_s) < 0.0:
            raise ValueError(f"kappa_s must not be negative, got {self.kappa_s}")


@dataclasses.dataclass(frozen=True)
class Rays:
    """The direct shear-wave ray from each source.

    Parameters
    ----------
    length_km : np.ndarray
        Length along the ray.
    time_s : np.ndarray
        Travel time.
    t_star_s : np.ndarray
        Travel time over quality factor, summed over the layers.
    takeoff_rad : np.ndarray
        Angle the ray leaves at, from straight down.
    """

    length_km: np.ndarray
    time_s: np.ndarray
    t_star_s: np.ndarray
    takeoff_rad: np.ndarray


def geodesic(sources: Sources, station: Station) -> tuple[np.ndarray, np.ndarray]:
    """Measure the way from each source to the station.

    Parameters
    ----------
    sources : Sources
        The rupture.
    station : Station
        The receiver.

    Returns
    -------
    distance : np.ndarray
        Distance over the ground, in km.
    azimuth : np.ndarray
        Azimuth at the source, in radians clockwise from north.
    """
    source = sources.longitude_deg, sources.latitude_deg
    site = station.longitude_deg, station.latitude_deg
    ends = np.broadcast_arrays(*source, *site)
    azimuth, _, metres = WGS84.inv(ends[0], ends[1], ends[2], ends[3])
    return metres / 1000.0, np.radians(azimuth)


def trace(layers: Layers, depth_km: np.ndarray, range_km: np.ndarray) -> Rays:
    """Shoot the direct shear-wave ray from each source to the surface.

    The unknown is q, the tangent of the ray's angle in the fastest layer it crosses. In
    a layer slower by a ratio r the tangent is r q / sqrt(1 + (1 - r^2) q^2), so the range
    is increasing and concave in q. Newton's method started left of the root climbs to it
    without overshooting, and no layer can ever be post-critical.

    Parameters
    ----------
    layers : Layers
        The medium.
    depth_km : np.ndarray
        Depth of each source.
    range_km : np.ndarray
        Distance over the ground from each source to the receiver.

    Returns
    -------
    Rays
        One ray for each source.
    """
    legs = np.clip(depth_km[:, None] - layers.top_km, 0.0, layers.thickness_km)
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


def site_gain(layers: Layers, bottom: int, frequency_hz: np.ndarray) -> np.ndarray:
    """Amplify a wave on its way up from a source's layer to the surface.

    Boore & Joyner (1997): the impedance contrast between the source and the average over
    the depth an S wave covers in a quarter period. The source's layer runs on for ever.

    Parameters
    ----------
    layers : Layers
        The medium.
    bottom : int
        Index of the source's layer.
    frequency_hz : np.ndarray
        Frequencies, none of them zero.

    Returns
    -------
    np.ndarray
        Amplification at each frequency.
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
