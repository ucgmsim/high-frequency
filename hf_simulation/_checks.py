"""Checks on the numbers that come in."""

import numpy as np
from numpy.typing import ArrayLike


def checked(
    name: str,
    values: ArrayLike,
    *,
    above: float = -np.inf,
    least: float = -np.inf,
    most: float = np.inf,
) -> np.ndarray:
    """Refuse values that are not finite, or are out of bounds.

    Parameters
    ----------
    name : str
        What to call the values in the error.
    values : ArrayLike
        The values.
    above : float, optional
        Bound they must exceed. Default none.
    least : float, optional
        Smallest value allowed. Default none.
    most : float, optional
        Largest value allowed. Default none.

    Returns
    -------
    np.ndarray
        The values, as floats.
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
