"""Validation shared by the input tables."""

import numpy as np
import numpy.typing as npt


def checked(
    name: str,
    values: npt.ArrayLike,
    *,
    positive: bool = False,
    limit: float = np.inf,
) -> np.ndarray:
    """Return `values` as floats, or raise if any is out of range.

    Parameters
    ----------
    name : str
        What to call the values in an error.
    values : npt.ArrayLike
        The values. Infinities and NaNs are never in range.
    positive : bool, optional
        Whether zero and negative values are out of range. Default False.
    limit : float, optional
        The largest magnitude in range.

    Returns
    -------
    np.ndarray
        The values, in double precision.

    Raises
    ------
    ValueError
        If a value is out of range. The message gives the first one and its index.
    """
    array = np.asarray(values, dtype=float)
    good = np.isfinite(array) & (np.abs(array) <= limit)
    if positive:
        good &= array > 0.0
    if not good.all():
        index = tuple(int(i) for i in np.argwhere(~good)[0])
        where = f" at index {index}" if index else ""
        wanted = "positive" if positive else "finite"
        wanted += f" and within {limit:g}" if np.isfinite(limit) else ""
        raise ValueError(f"{name} must be {wanted}, got {array[index]}{where}")
    return array
