"""The rupture as point sources, and the spectrum of each source."""

import dataclasses
from collections.abc import Sequence
from typing import Self

import numpy as np
import pyproj

from hf_simulation._checks import _checked
from hf_simulation.types import Array, Indices, Mask, Matrix, Vector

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
    longitude_deg : Vector
        WGS84 longitude of the centre of each source.
    latitude_deg : Vector
        WGS84 latitude of the centre.
    depth_km : Vector
        Depth of the centre, positive down.
    area_km2 : Vector
        Fault area of each source.
    strike_deg : Vector
        Strike, clockwise from true north.
    dip_deg : Vector
        Dip from the horizontal.
    rake_deg : Vector
        Rake.
    moment_n_m : Vector
        Seismic moment. Zero is permitted.
    rupture_time_s : Vector
        Time from the origin time to the rupture of each source.
    rupture_speed_fraction : Vector
        Rupture speed / local shear-wave speed. See `rupture_speed_fraction`.
    stress_drop_bars : Vector
        Brune stress parameter.
    """

    longitude_deg: Vector
    latitude_deg: Vector
    depth_km: Vector
    area_km2: Vector
    strike_deg: Vector
    dip_deg: Vector
    rake_deg: Vector
    moment_n_m: Vector
    rupture_time_s: Vector
    rupture_speed_fraction: Vector
    stress_drop_bars: Vector

    def __post_init__(self) -> None:
        """Broadcast and flatten the fields, and make sure that they are correct."""
        columns = {
            name: _checked(name, values, **BOUNDS.get(name, {}))
            for name, values in vars(self).items()
        }
        for name, column in zip(
            columns, np.broadcast_arrays(*columns.values()), strict=True
        ):
            object.__setattr__(self, name, column.ravel())

    def where(self, keep: Mask | Indices) -> Self:
        """Keep only some of the sources.

        Parameters
        ----------
        keep : Mask or Indices
            Mask or indices of the sources to keep.

        Returns
        -------
        Self
            The sources that remain.
        """
        kept = {name: column[keep] for name, column in vars(self).items()}
        return dataclasses.replace(self, **kept)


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
) -> tuple[Matrix, Matrix, Matrix]:
    """Divide a plane into cells and find the true centre of each cell.

    The input position is on the top edge of the plane, halfway along it. The output
    positions are half a cell in from the edges of each cell, both along strike and down
    dip. Thus the first row is half a cell width below the top edge.

    Parameters
    ----------
    longitude_deg : float
        Longitude of the middle of the top edge.
    latitude_deg : float
        Latitude of the middle of the top edge.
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
    longitude_deg : Matrix
        Longitudes of the centres, (down dip, along strike).
    latitude_deg : Matrix
        Latitudes, with the same shape.
    depth_km : Matrix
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
    depth_km: Array,
    hypocentre_depth_km: float,
    *,
    fraction: float = 0.8,
    shallow: float = 0.6,
    deep: float = 0.6,
) -> Array:
    """Calculate rupture speed / local shear-wave speed, Graves & Pitarka (2010, 2015).

    Rupture is slower in a shallow zone and a deep zone. The deep zone starts at 15 km,
    or at the hypocentre if that is deeper. `scatter_rupture_speed` makes the values
    vary at random.

    Parameters
    ----------
    depth_km : Array
        Depth of each source.
    hypocentre_depth_km : float
        Depth of the deepest hypocentre.
    fraction : float, optional
        Value between the two zones. Default: 0.8, the published value.
    shallow : float, optional
        Multiplier in the shallow zone. Default: 0.6, the value in production and in
        the SCEC Broadband Platform. The published value is 0.7.
    deep : float, optional
        Multiplier in the deep zone. Default: 0.6, the value in production and in the
        SCEC Broadband Platform. The published value is 0.7.

    Returns
    -------
    Array
        The value at each source.
    """
    lower = max(0.0, hypocentre_depth_km - DEEP_KM[0])
    knots = [*SHALLOW_KM, DEEP_KM[0] + lower, DEEP_KM[1] + lower]
    return fraction * np.interp(depth_km, knots, [shallow, 1.0, 1.0, deep])


def scatter_rupture_speed(
    fraction: Array, *, rng: np.random.Generator, sigma: float = 0.1
) -> Array:
    """Multiply each rupture speed by log-normal noise, up to a ceiling.

    Call this function one time for each event, not for each station.

    Parameters
    ----------
    fraction : Array
        Rupture speed / local shear-wave speed. See `rupture_speed_fraction`.
    rng : np.random.Generator
        Random generator for the noise.
    sigma : float, optional
        Standard deviation of the logarithm. Default: 0.1, the production value.

    Returns
    -------
    Array
        The value at each source, 1.4 or less.
    """
    noise = np.exp(sigma * rng.standard_normal(fraction.shape))
    return np.minimum(fraction * noise, FASTEST)


def _corner_scale(dip_deg: Vector, rake_deg: Vector, c_alpha: float) -> Vector:
    """Calculate alpha_T, which divides the corner frequency, G&P (2015) eq. 3.

    It increases the corner frequency of reverse faults with a small dip.
    """
    dip = np.clip((90.0 - dip_deg) / 45.0, 0.0, 1.0)
    rake = np.clip(1.0 - np.abs((rake_deg + 180.0) % 360.0 - 270.0) / 90.0, 0.0, 1.0)
    return 1.0 / (1.0 + dip * rake * c_alpha)


def _brune_shape(frequency_hz: Array, corner_hz: Array) -> Array:
    """Calculate the Brune (1970) displacement spectrum, for a long-period level of 1."""
    return 1.0 / (1.0 + (frequency_hz / corner_hz) ** 2)


def _brune(
    sources: Sources, shear_speed_km_s: Vector, c0: float, c_alpha: float
) -> tuple[Vector, Vector]:
    """Calculate the long-period level (dyn cm) and the corner frequency (Hz).

    The spectrum includes Frankel's factor, G&P (2010) eq. 12. The sources have
    independent phases, so their power adds. Thus the level is m_i sqrt(A / a_i), for
    moment m_i, source area a_i and total area A.
    """
    area = sources.area_km2
    share = area / area.sum()
    moment = sources.moment_n_m * NEWTON_METRE
    scale = _corner_scale(sources.dip_deg, sources.rake_deg, c_alpha)
    speed = sources.rupture_speed_fraction * shear_speed_km_s
    corner = c0 * speed / (scale * np.pi * np.sqrt(area))
    stress_moment = sources.stress_drop_bars * BAR_KM3 * area**1.5
    frankel = moment.sum() * np.sqrt(share) / stress_moment
    return moment / np.sqrt(share), corner / np.sqrt(frankel)
