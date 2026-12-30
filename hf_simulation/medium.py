"""Rays, attenuation and site gain between the rupture and a station."""

import dataclasses
from typing import Protocol

import numpy as np

from hf_simulation._checks import _checked
from hf_simulation.sources import WGS84, Sources
from hf_simulation.types import Array, Indices, Matrix, Vector


@dataclasses.dataclass(frozen=True)
class Station:
    """A station at the surface, with its attenuation.

    Parameters
    ----------
    longitude_deg : float
        WGS84 longitude.
    latitude_deg : float
        WGS84 latitude.
    kappa_s : float
        Near-surface attenuation, Anderson & Hough (1984). The New Zealand production
        value is 0.045 s.
    q_exponent : float
        Exponent x in Q(f) = Q0 f^x. The New Zealand production value is 0.6.
    """

    longitude_deg: float
    latitude_deg: float
    kappa_s: float
    q_exponent: float

    def __post_init__(self) -> None:
        """Make sure that the values are correct."""
        _checked("longitude_deg", self.longitude_deg)
        _checked("latitude_deg", self.latitude_deg, least=-90.0, most=90.0)
        _checked("q_exponent", self.q_exponent)
        _checked("kappa_s", self.kappa_s, least=0.0)


@dataclasses.dataclass(frozen=True)
class Rays:
    """The direct shear-wave ray from each source to a station.

    Parameters
    ----------
    length_km : Vector
        Length of the ray. The amplitude decreases as 1 / length.
    time_s : Vector
        Travel time.
    t_star_s : Vector
        Integral of 1 / Q0 over the travel time.
    azimuth_rad : Vector
        Direction of the ray at the source, clockwise from north.
    takeoff_rad : Vector
        Angle between the ray and the downward vertical, at the source.
    """

    length_km: Vector
    time_s: Vector
    t_star_s: Vector
    azimuth_rad: Vector
    takeoff_rad: Vector


class Medium(Protocol):
    """A model of the ground between the rupture and a station.

    `simulate` accepts any object with these methods. `Layers` is the 1-D model.
    """

    def properties_at(self, sources: Sources) -> tuple[Vector, Vector]:
        """Find the shear-wave speed and density at each source.

        Parameters
        ----------
        sources : Sources
            The rupture.

        Returns
        -------
        vs_km_s : Vector
            Shear-wave speed at each source.
        density_g_cm3 : Vector
            Density at each source.
        """
        ...

    def trace(self, sources: Sources, station: Station) -> Rays:
        """Find the direct shear-wave ray from each source to the station.

        Parameters
        ----------
        sources : Sources
            The rupture.
        station : Station
            The station.

        Returns
        -------
        Rays
            One ray for each source.
        """
        ...

    def site_gain(
        self, sources: Sources, station: Station, frequency_hz: Vector
    ) -> Matrix:
        """Calculate the gain from each source to the station.

        Parameters
        ----------
        sources : Sources
            The rupture.
        station : Station
            The station.
        frequency_hz : Vector
            Frequencies, more than zero.

        Returns
        -------
        Matrix
            Gain in amplitude, (source, frequency).
        """
        ...


@dataclasses.dataclass(frozen=True)
class Layers:
    """A 1-D model of the ground, from the surface down.

    The last layer is a half-space.

    Parameters
    ----------
    thickness_km : Vector
        Thickness of each layer. The model ignores the last value.
    vs_km_s : Vector
        Shear-wave speed.
    density_g_cm3 : Vector
        Density.
    qs : Vector
        Shear-wave quality factor Q0, in Q(f) = Q0 f^x.
    """

    thickness_km: Vector
    vs_km_s: Vector
    density_g_cm3: Vector
    qs: Vector

    def __post_init__(self) -> None:
        """Make sure that the layers are correct, and make the half-space infinite."""
        thickness = np.array(self.thickness_km, dtype=float)
        _checked("thickness_km", thickness[:-1], above=0.0)
        thickness[-1:] = np.inf
        object.__setattr__(self, "thickness_km", thickness)
        for name in ("vs_km_s", "density_g_cm3", "qs"):
            column = _checked(name, getattr(self, name), above=0.0)
            object.__setattr__(self, name, column)
        shapes = {np.shape(column) for column in vars(self).values()}
        if shapes != {(thickness.size,)} or thickness.size == 0:
            raise ValueError("Layers needs one value of each property per layer")

    @property
    def top_km(self) -> Vector:
        """Vector: Depth to the top of each layer."""
        return np.concatenate([[0.0], np.cumsum(self.thickness_km[:-1])])

    def index(self, depth_km: Vector) -> Indices:
        """Find the layer that contains each depth.

        Parameters
        ----------
        depth_km : Vector
            Depths below the surface.

        Returns
        -------
        Indices
            Index of each layer. At an interface, this is the layer above.
        """
        return np.searchsorted(self.top_km, depth_km, side="left") - 1

    def properties_at(self, sources: Sources) -> tuple[Vector, Vector]:
        """Find the speed and density of the layer that contains each source.

        Parameters
        ----------
        sources : Sources
            The rupture.

        Returns
        -------
        vs_km_s : Vector
            Shear-wave speed at each source.
        density_g_cm3 : Vector
            Density at each source.
        """
        layer = self.index(sources.depth_km)
        return self.vs_km_s[layer], self.density_g_cm3[layer]

    def trace(self, sources: Sources, station: Station) -> Rays:
        """Find the direct shear-wave ray from each source to the station.

        Parameters
        ----------
        sources : Sources
            The rupture.
        station : Station
            The station.

        Returns
        -------
        Rays
            One ray for each source.
        """
        range_km, azimuth_rad = _geodesic(sources, station)
        return _trace(self, sources.depth_km, range_km, azimuth_rad)

    def site_gain(
        self, sources: Sources, station: Station, frequency_hz: Vector
    ) -> Matrix:
        """Calculate the quarter-wavelength site gain, Boore & Joyner (1997).

        Parameters
        ----------
        sources : Sources
            The rupture.
        station : Station
            The station. It has no effect, because the layers are the same everywhere.
        frequency_hz : Vector
            Frequencies, more than zero.

        Returns
        -------
        Matrix
            Gain in amplitude, (source, frequency).
        """
        bottoms, which = np.unique(self.index(sources.depth_km), return_inverse=True)
        return _site_gain(self, bottoms, frequency_hz)[which]


def _geodesic(sources: Sources, station: Station) -> tuple[Vector, Vector]:
    """Calculate distance (km) and azimuth (radians) from each source to the station."""
    from_lon, from_lat, to_lon, to_lat = np.broadcast_arrays(
        sources.longitude_deg,
        sources.latitude_deg,
        station.longitude_deg,
        station.latitude_deg,
    )
    azimuth, _, metres = WGS84.inv(from_lon, from_lat, to_lon, to_lat)
    return metres / 1000.0, np.radians(azimuth)


def _trace(
    layers: Layers,
    depth_km: Vector,
    range_km: Vector,
    azimuth_rad: Vector,
) -> Rays:
    """Find the ray that reaches the surface at each range.

    The unknown is the tangent of the ray angle in the fastest layer. Range is a concave
    function of this tangent, so Newton's method always converges from below.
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
        azimuth_rad=azimuth_rad,
        takeoff_rad=np.pi - np.arcsin(np.minimum(slowness * source_speed, 1.0)),
    )


def _site_gain(layers: Layers, bottom: int | Indices, frequency_hz: Vector) -> Array:
    """Calculate the site gain for sources in the layers with index `bottom`.

    The layer that contains the source has no lower limit, so the source can be at the
    top of it.
    """
    time = layers.thickness_km[:-1] / layers.vs_km_s[:-1]
    mass = time * layers.density_g_cm3[:-1]
    return _quarter_wavelength_gain(
        frequency_hz,
        layers.top_km,
        np.append(0.0, np.cumsum(time)),
        np.append(0.0, np.cumsum(mass)),
        layers.top_km[bottom],
        layers.vs_km_s[bottom],
        layers.density_g_cm3[bottom],
    )


def _quarter_wavelength_gain(
    frequency_hz: Vector,
    depth_km: Vector,
    time_s: Vector,
    mass: Vector,
    source_depth_km: Array,
    speed_km_s: Array,
    density_g_cm3: Array,
) -> Array:
    """Calculate the quarter-wavelength gain, Boore & Joyner (1997), (source, frequency).

    `time_s` is the travel time from the surface to each `depth_km`, and `mass` is the
    integral of density over that time. The material at the source has no lower limit. A
    frequency of zero is not permitted.
    """
    depth, speed, density = (
        np.asarray(value)[..., None]
        for value in (source_depth_km, speed_km_s, density_g_cm3)
    )
    # A wave goes down for a quarter of its period: along the column as far as the source,
    # and then on through the material at the source. The mean speed is the depth it
    # reaches over that time, and the mean density is the mass over that time.
    quarter = 0.25 / frequency_hz
    bottom = np.interp(depth, depth_km, time_s)
    beyond = np.maximum(quarter - bottom, 0.0)
    reached = speed * beyond
    reached += np.minimum(np.interp(quarter, time_s, depth_km), depth)
    crossed = density * beyond
    crossed += np.minimum(
        np.interp(quarter, time_s, mass), np.interp(bottom, time_s, mass)
    )
    return quarter * np.sqrt(speed * density / (reached * crossed))
