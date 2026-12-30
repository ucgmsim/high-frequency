"""Input checks."""

import numpy as np
from numpy.typing import ArrayLike

from hf_simulation.types import Array, Vector


def _checked(
    name: str,
    values: ArrayLike,
    *,
    above: float = -np.inf,
    least: float = -np.inf,
    most: float = np.inf,
) -> Array:
    """Return the values as floats, or raise an error if one is not permitted.

    Values must be finite. They must be larger than `above`, and from `least` to `most`.
    """
    array = np.asarray(values, dtype=float)
    good = np.isfinite(array) & (array > above) & (array >= least) & (array <= most)
    if not good.all():
        index = tuple(int(i) for i in np.argwhere(~good)[0])
        where = f" at index {index}" if index else ""
        bounds = {">": above, ">=": least, "<=": most}
        limits = [f"{sign} {x:g}" for sign, x in bounds.items() if np.isfinite(x)]
        wanted = " and ".join(["finite", *limits])
        raise ValueError(f"{name} must be {wanted}, got {array[index]}{where}")
    return array


def _checked_knots(name: str, values: ArrayLike, *, count: int = 1) -> Vector:
    """Return the values as floats, or raise an error if they do not go up from zero.

    There must be `count` of them or more.
    """
    knots = _checked(name, values)
    if knots.ndim != 1 or len(knots) < count:
        raise ValueError(f"{name} must be a row of {count} or more")
    if knots[0] != 0.0 or np.any(np.diff(knots) <= 0.0):
        raise ValueError(f"{name} must increase from zero")
    return knots
