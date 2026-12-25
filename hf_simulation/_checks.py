"""Input checks."""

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
    """Raise an error for values that are not finite or not in the limits.

    Parameters
    ----------
    name : str
        Name of the values, for the error message.
    values : ArrayLike
        Values to check.
    above : float, optional
        Exclusive lower limit. Default: no limit.
    least : float, optional
        Lower limit. Default: no limit.
    most : float, optional
        Upper limit. Default: no limit.

    Returns
    -------
    np.ndarray
        The values as floats.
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
