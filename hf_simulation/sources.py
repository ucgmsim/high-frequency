"""The rupture as point sources, and the spectrum of each source."""

import dataclasses
from collections.abc import Sequence
from typing import Self

import numpy as np
import pyproj

from hf_simulation._checks import checked

NEWTON_METRE = 1.0e7  # dyn cm
BAR_KM3 = 1.0e21  # dyn cm
WGS84 = pyproj.Geod(ellps="WGS84")

SHALLOW_KM = (5.0, 8.0)  # the shallow weak zone fades out over these depths, G&P (2010)
DEEP_KM = (15.0, 20.0)  # and the deep one fades in over these, G&P (2015)
FASTEST = 1.4  # ceiling on a scattered rupture speed, as a fraction of the shear speed

BOUNDS = {
    "latitude_deg": {"least": -90.0, "most": 90.0},
    "depth_km": {"above": 0.0},
    "area_km2": {"above": 0.0},
    "moment_n_m": {"least": 0.0},
    "rupture_speed_fraction": {"above": 0.0},
    "stress_drop_bars": {"above": 0.0},
}


@dataclasses.dataclass(frozen=True)
class Sources:
    """The rupture as a table of point sources.

    The fields broadcast together. Thus a field can be a scalar or a grid.

    Parameters
    ----------
    longitude_deg : np.ndarray
        WGS84 longitude.
    latitude_deg : np.ndarray
        WGS84 latitude.
    depth_km : np.ndarray
        Depth, positive down.
    area_km2 : np.ndarray
        Fault area of each source.
    strike_deg : np.ndarray
        Strike, clockwise from true north.
    dip_deg : np.ndarray
        Dip from the horizontal.
    rake_deg : np.ndarray
        Rake.
    moment_n_m : np.ndarray
        Seismic moment. Zero is permitted.
    rupture_time_s : np.ndarray
        Time from the origin time to the rupture of each source.
    rupture_speed_fraction : np.ndarray
        Rupture speed / local shear-wave speed. See `rupture_speed_fraction`.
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
        """Broadcast and flatten the fields, and make sure that they are correct."""
        columns = {
            name: checked(name, values, **BOUNDS.get(name, {}))
            for name, values in vars(self).items()
        }
        for name, column in zip(
            columns, np.broadcast_arrays(*columns.values()), strict=True
        ):
            object.__setattr__(self, name, column.ravel())

    def where(self, keep: np.ndarray) -> Self:
        """Keep only some of the sources.

        Parameters
        ----------
        keep : np.ndarray
            Mask or indices of the sources to keep.

        Returns
        -------
        Self
            The sources that remain.
        """
        return type(self)(*(column[keep] for column in vars(self).values()))


def concatenate(parts: Sequence[Sources]) -> Sources:
    """Put the planes of a rupture into one table.

    Parameters
    ----------
    parts : Sequence of Sources
        The planes, in any sequence.

    Returns
    -------
    Sources
        All sources of all planes.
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
    cell_length_km: float,
    cell_width_km: float,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Divide a plane into cells and find the centre of each cell.

    Parameters
    ----------
    longitude_deg : float
        Longitude of the centre of the top edge.
    latitude_deg : float
        Latitude of the centre of the top edge.
    strike_deg : float
        Strike, clockwise from true north. The plane dips to the right of the strike.
    dip_deg : float
        Dip from the horizontal.
    top_depth_km : float
        Depth of the top edge.
    cell_length_km : float
        Cell length along strike.
    cell_width_km : float
        Cell width down dip.
    shape : tuple of int
        Number of cells down dip and along strike.

    Returns
    -------
    longitude_deg : np.ndarray
        Longitudes, (down dip, along strike).
    latitude_deg : np.ndarray
        Latitudes, with the same shape.
    depth_km : np.ndarray
        Depths, with the same shape.
    """
    row, column = np.indices(shape) + 0.5
    along = (column - shape[1] / 2) * cell_length_km
    down = row * cell_width_km
    dip = np.radians(dip_deg)
    across = down * np.cos(dip)
    longitude, latitude, _ = WGS84.fwd(
        np.full(shape, longitude_deg),
        np.full(shape, latitude_deg),
        strike_deg + np.degrees(np.arctan2(across, along)),
        1000.0 * np.hypot(across, along),
    )
    return longitude, latitude, top_depth_km + down * np.sin(dip)


def rupture_speed_fraction(
    depth_km: np.ndarray,
    hypocentre_depth_km: float,
    *,
    rng: np.random.Generator,
    fraction: float = 0.8,
    shallow: float = 0.6,
    deep: float = 0.6,
    sigma: float = 0.1,
) -> np.ndarray:
    """Calculate rupture speed / local shear-wave speed, Graves & Pitarka (2010, 2015).

    Rupture is slower in a shallow zone and a deep zone. The deep zone starts at 15 km,
    or at the hypocentre if that is deeper. Call this function one time for each event,
    not for each station.

    Parameters
    ----------
    depth_km : np.ndarray
        Depth of each source.
    hypocentre_depth_km : float
        Depth of the deepest hypocentre.
    rng : np.random.Generator
        Random generator for the scatter.
    fraction : float, optional
        Value between the two zones. Default: 0.8, the published value.
    shallow : float, optional
        Multiplier in the shallow zone. Default: 0.6, the New Zealand value. The
        published value is 0.7.
    deep : float, optional
        Multiplier in the deep zone. Default: 0.6, the production value. The published
        value is 0.7.
    sigma : float, optional
        Log-normal scatter between sources. Default: 0.1, the production value.
        Zero gives no scatter.

    Returns
    -------
    np.ndarray
        The value at each source.
    """
    lower = max(0.0, hypocentre_depth_km - DEEP_KM[0])
    knots = [*SHALLOW_KM, DEEP_KM[0] + lower, DEEP_KM[1] + lower]
    mean = fraction * np.interp(depth_km, knots, [shallow, 1.0, 1.0, deep])
    scatter = np.exp(sigma * rng.standard_normal(np.shape(depth_km)))
    return np.minimum(mean * scatter, FASTEST)


def corner_scale(
    dip_deg: np.ndarray, rake_deg: np.ndarray, c_alpha: float
) -> np.ndarray:
    """Calculate alpha_T, which divides the corner frequency, G&P (2015) eq. 3.

    It increases the corner frequency of reverse faults with a small dip.

    Parameters
    ----------
    dip_deg : np.ndarray
        Dips.
    rake_deg : np.ndarray
        Rakes.
    c_alpha : float
        Size of the effect.

    Returns
    -------
    np.ndarray
        The divisor for each source.
    """
    dip = np.clip((90.0 - dip_deg) / 45.0, 0.0, 1.0)
    rake = np.clip(1.0 - np.abs((rake_deg + 180.0) % 360.0 - 270.0) / 90.0, 0.0, 1.0)
    return 1.0 / (1.0 + dip * rake * c_alpha)


def brune(
    sources: Sources, shear_speed_km_s: np.ndarray, c0: float, c_alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate the Brune spectrum of each source.

    This spectrum includes Frankel's factor, G&P (2010) eq. 12. The sources have
    independent phases, so their power adds. Thus the long-period level is m_i sqrt(A /
    a_i), for moment m_i, source area a_i and total area A.

    Parameters
    ----------
    sources : Sources
        The rupture.
    shear_speed_km_s : np.ndarray
        Shear-wave speed at each source.
    c0 : float
        Corner-frequency constant, G&P (2010) eq. 13.
    c_alpha : float
        Effect of the mechanism on the corner frequency.

    Returns
    -------
    moment : np.ndarray
        Long-period level, in dyn cm.
    corner : np.ndarray
        Corner frequency, in Hz.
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
