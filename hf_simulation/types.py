"""Array types, which give the number of axes and the data type."""

from typing import Any

import numpy as np

type Array = np.ndarray[tuple[Any, ...], np.dtype[np.float64]]
"""Floats with any number of axes. It is accepted where a type below is needed."""

type Vector = np.ndarray[tuple[int], np.dtype[np.float64]]
"""Floats with one axis."""

type Matrix = np.ndarray[tuple[int, int], np.dtype[np.float64]]
"""Floats with two axes."""

type Array3D = np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
"""Floats with three axes."""

type Array4D = np.ndarray[tuple[int, int, int, int], np.dtype[np.float64]]
"""Floats with four axes."""

type Floats = np.ndarray[tuple[Any, ...], np.dtype[np.floating]]
"""Floats with any number of axes, in single or double precision."""

type Grid = np.ndarray[tuple[int, int, int], np.dtype[np.floating]]
"""Values at (easting, northing, depth), in single or double precision."""

type GridIndices = np.ndarray[tuple[Any, ...], np.dtype[np.int64]]
"""Positions in a grid as if it had one axis. They can be larger than 2^31."""

type Indices = np.ndarray[tuple[int], np.dtype[np.intp]]
"""Positions in an array with one axis."""

type Mask = np.ndarray[tuple[int], np.dtype[np.bool_]]
"""One true or false value for each row."""

type SeedVector = np.ndarray[tuple[int], np.dtype[np.uint64]]
"""Seeds for `np.random.default_rng`."""
