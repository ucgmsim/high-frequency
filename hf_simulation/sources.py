"""The rupture: a table of point sources, and the spectrum each one radiates."""

import dataclasses
from collections.abc import Sequence
from typing import Self

import numpy as np
import pyproj

from hf_simulation._checks import checked

__all__ = ["Sources", "concatenate", "plane_centres", "rupture_speed_fraction"]

NEWTON_METRE = 1.0e7  # dyn cm
BAR_KM3 = 1.0e21  # dyn cm
WGS84 = pyproj.Geod(ellps="WGS84")

SHALLOW_KM = (5.0, 8.0)  # the shallow weak zone fades out over these depths, G&P (2010)
DEEP_KM = (15.0, 20.0)  # and the deep one fades in over these, G&P (2015)
FASTEST = 1.4  # ceiling on a scattered rupture speed, as a fraction of the shear speed


@dataclasses.dataclass(frozen=True)
class Sources:
    """The rupture as point sources: one entry of each array per source, in any order.

    The fields are broadcast against each other and flattened, so a value every source
    shares can be a scalar, and a gridded fault can be passed as grids.

    Parameters
    ----------
    longitude_deg : np.ndarray
        WGS84 longitude.
    latitude_deg : np.ndarray
        WGS84 latitude.
    depth_km : np.ndarray
        Depth, positive down.
    area_km2 : np.ndarray
        The part of the fault each source stands for. Areas may differ.
    strike_deg : np.ndarray
        Strike, clockwise from true north.
    dip_deg : np.ndarray
        Dip from horizontal.
    rake_deg : np.ndarray
        Rake.
    moment_n_m : np.ndarray
        Seismic moment. A source may have none.
    rupture_time_s : np.ndarray
        When each source ruptures, after the origin time.
    rupture_speed_fraction : np.ndarray
        Rupture speed over the local shear-wave speed. See `rupture_speed_fraction`.
    stress_drop_bars : np.ndarray
        Brune stress parameter.
    """

    longitude_deg: np.ndarray
    latitude_deg: np.ndarray
    depth_km: np.ndarray
    area_km2: np.ndarray
    strike_deg: np.ndarray
    dip_deg: np.ndarray
    rake_deg: np.ndarray
    moment_n_m: np.ndarray
    rupture_time_s: np.ndarray
    rupture_speed_fraction: np.ndarray
    stress_drop_bars: np.ndarray

    def __post_init__(self) -> None:
        """Broadcast, flatten and check the fields."""
        positive = {
            "depth_km",
            "area_km2",
            "rupture_speed_fraction",
            "stress_drop_bars",
        }
        limits = {"latitude_deg": 90.0}
        columns = {
            name: checked(
                name,
                values,
                positive=name in positive,
                limit=limits.get(name, np.inf),
            )
            for name, values in vars(self).items()
        }
        for name, column in zip(
            columns, np.broadcast_arrays(*columns.values()), strict=True
        ):
            object.__setattr__(self, name, column.ravel())
        if np.any(self.moment_n_m < 0.0):
            raise ValueError("moment_n_m must not be negative")

    def where(self, keep: np.ndarray) -> Self:
        """Select sources.

        Parameters
        ----------
        keep : np.ndarray
            Which sources to keep, as a mask or as indices.

        Returns
        -------
        Self
            Those sources.
        """
        return type(self)(*(column[keep] for column in vars(self).values()))


def concatenate(parts: Sequence[Sources]) -> Sources:
    """Join the planes of a rupture into one table.

    Parameters
    ----------
    parts : Sequence of Sources
        The planes, in any order.

    Returns
    -------
    Sources
        Every source of every plane.
    """
    columns = zip(*(vars(part).values() for part in parts), strict=True)
    return Sources(*(np.concatenate(column) for column in columns))


def plane_centres(
    longitude_deg: float,
    latitude_deg: float,
    *,
    strike_deg: float,
    dip_deg: float,
    top_depth_km: float,
    length_km: float,
    width_km: float,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Divide a dipping plane into a grid, and return the middle of each cell.

    Parameters
    ----------
    longitude_deg : float
        Longitude of the middle of the plane's top edge.
    latitude_deg : float
        Latitude of the middle of the plane's top edge.
    strike_deg : float
        Strike, clockwise from true north. The plane dips to the right of it.
    dip_deg : float
        Dip from horizontal.
    top_depth_km : float
        Depth of the top edge.
    length_km : float
        Length of the plane along strike.
    width_km : float
        Width of the plane down dip.
    shape : tuple of int
        Number of cells down dip, and along strike.

    Returns
    -------
    longitude_deg : np.ndarray
        Longitudes, indexed down dip and then along strike.
    latitude_deg : np.ndarray
        Latitudes, likewise.
    depth_km : np.ndarray
        Depths, likewise.
    """
    down, along = (np.indices(shape) + 0.5) / np.reshape(shape, (2, 1, 1))
    along = (along - 0.5) * length_km
    dip = np.radians(dip_deg)
    across = down * width_km * np.cos(dip)
    longitude, latitude, _ = WGS84.fwd(
        np.full(shape, longitude_deg),
        np.full(shape, latitude_deg),
        strike_deg + np.degrees(np.arctan2(across, along)),
        1000.0 * np.hypot(across, along),
    )
    return longitude, latitude, top_depth_km + down * width_km * np.sin(dip)


def rupture_speed_fraction(
    depth_km: np.ndarray,
    hypocentre_depth_km: float,
    *,
    rng: np.random.Generator | None = None,
    fraction: float = 0.8,
    shallow: float = 0.6,
    deep: float = 0.6,
    sigma: float = 0.1,
) -> np.ndarray:
    """Rupture speed over the local shear-wave speed, slower in two weak zones.

    Graves & Pitarka (2010, 2015). The deep zone starts at 15 km, or at the hypocentre if
    that is deeper. Draw the scatter once for an event, not once for each station.

    Parameters
    ----------
    depth_km : np.ndarray
        Depth of each source.
    hypocentre_depth_km : float
        Depth of the hypocentre, or of the deepest one if there are several.
    rng : np.random.Generator, optional
        Source of the scatter. Without one there is no scatter.
    fraction : float, optional
        The fraction between the weak zones. Default 0.8, as published.
    shallow : float, optional
        Factor on it in the shallow zone. Default 0.6, New Zealand's calibrated value.
        The published value is 0.7.
    deep : float, optional
        Factor on it in the deep zone. Default 0.6, as production uses. The published
        value is 0.7.
    sigma : float, optional
        Log-normal scatter between sources. Default 0.1, as production uses.

    Returns
    -------
    np.ndarray
        The fraction at each source.
    """
    lower = max(0.0, hypocentre_depth_km - DEEP_KM[0])
    knots = [*SHALLOW_KM, DEEP_KM[0] + lower, DEEP_KM[1] + lower]
    mean = fraction * np.interp(depth_km, knots, [shallow, 1.0, 1.0, deep])
    if rng is None:
        return mean
    scatter = np.exp(sigma * rng.standard_normal(np.shape(depth_km)))
    return np.minimum(mean * scatter, FASTEST)


def corner_scale(
    dip_deg: np.ndarray, rake_deg: np.ndarray, c_alpha: float
) -> np.ndarray:
    """Scale the corner by mechanism: shallow-dipping thrusts have higher corners.

    Parameters
    ----------
    dip_deg : np.ndarray
        Dips.
    rake_deg : np.ndarray
        Rakes.
    c_alpha : float
        Strength of the effect.

    Returns
    -------
    np.ndarray
        The factor that divides the corner, alpha_T in Graves & Pitarka (2015) eq. 3.
    """
    dip = np.clip((90.0 - dip_deg) / 45.0, 0.0, 1.0)
    rake = np.clip(1.0 - np.abs((rake_deg + 180.0) % 360.0 - 270.0) / 90.0, 0.0, 1.0)
    return 1.0 / (1.0 + dip * rake * c_alpha)


def brune(
    sources: Sources, shear_speed_km_s: np.ndarray, c0: float, c_alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Find the Brune spectrum of each source.

    G&P (2010) eq. 12 multiplies a subfault's spectrum by Frankel's factor. The product is
    one Brune spectrum, which two limits fix. At long periods the sources add in
    quadrature, since their phases are independent, so moment m_i counts as
    m_i sqrt(A / a_i): N equal sources then sum to the whole moment. At short periods the
    level is stress * a^(3/2) * f_ci^2, scaled by slip over mean slip.

    Parameters
    ----------
    sources : Sources
        The rupture.
    shear_speed_km_s : np.ndarray
        Shear-wave speed at each source.
    c0 : float
        Corner-frequency constant, G&P (2010) eq. 13.
    c_alpha : float
        Strength of the mechanism's effect on the corner.

    Returns
    -------
    moment : np.ndarray
        Long-period level, as a moment in dyn cm.
    corner : np.ndarray
        Corner frequency in Hz.
    """
    area = sources.area_km2
    share = area / area.sum()
    moment = sources.moment_n_m * NEWTON_METRE
    scale = corner_scale(sources.dip_deg, sources.rake_deg, c_alpha)
    speed = sources.rupture_speed_fraction * shear_speed_km_s
    corner = c0 * speed / (scale * np.pi * np.sqrt(area))
    stress_moment = sources.stress_drop_bars * BAR_KM3 * area**1.5
    frankel = moment.sum() * np.sqrt(share) / stress_moment
    return moment / np.sqrt(share), corner / np.sqrt(frankel)
