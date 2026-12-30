"""The effect of distance on duration."""

import dataclasses

import numpy as np

from hf_simulation._checks import _checked
from hf_simulation.types import Vector


@dataclasses.dataclass(frozen=True)
class PathDuration:
    """The duration that the path adds, as a piecewise-linear table.

    Parameters
    ----------
    distance_km : tuple of float
        Distances in the table. They start at zero and increase.
    duration_s : tuple of float
        Duration at each distance.
    tail_s_km : float
        Slope after the last distance.
    """

    distance_km: tuple[float, ...]
    duration_s: tuple[float, ...]
    tail_s_km: float

    def __post_init__(self) -> None:
        """Make sure that the table is correct."""
        _checked("distance_km", self.distance_km)
        _checked("duration_s", self.duration_s, least=0.0)
        _checked("tail_s_km", self.tail_s_km, least=0.0)
        if len(self.distance_km) != len(self.duration_s):
            raise ValueError("distance_km and duration_s must have the same length")
        if self.distance_km[0] != 0.0 or np.any(np.diff(self.distance_km) <= 0.0):
            raise ValueError("distance_km must increase from zero")

    def __call__(self, distance_km: Vector) -> Vector:
        """Interpolate the table.

        Parameters
        ----------
        distance_km : Vector
            Distances from source to station.

        Returns
        -------
        Vector
            Path duration at each distance, in seconds.
        """
        beyond = np.maximum(distance_km - self.distance_km[-1], 0.0)
        within = np.interp(distance_km, self.distance_km, self.duration_s)
        return within + self.tail_s_km * beyond


GRAVES_PITARKA_2010 = PathDuration((0.0,), (0.0,), 0.063)
"""Graves & Pitarka (2010), eq. 17."""

BOORE_THOMPSON_2014 = PathDuration(
    (0.0, 7.0, 45.0, 125.0, 175.0, 270.0), (0.0, 2.4, 8.4, 10.9, 17.4, 34.2), 0.156
)
"""Boore & Thompson (2014), table 1. For active crustal regions."""

BOORE_THOMPSON_2015 = PathDuration(
    (0.0, 15.0, 35.0, 50.0, 125.0, 200.0, 392.0, 600.0),
    (0.0, 2.6, 17.5, 25.1, 25.1, 28.5, 46.0, 69.1),
    0.111,
)
"""Boore & Thompson (2015). For stable continental regions."""
