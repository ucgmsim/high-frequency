"""The radiation pattern of a double couple."""

import numpy as np

from hf_simulation.sources import Sources
from hf_simulation.types import Array, Matrix, Vector

CONE = np.radians(45.0)  # half-width of the horizontals' average, G&P (2010)
VERTICAL_CONE = np.radians(40.0)
NODE, WEIGHT = np.polynomial.legendre.leggauss(5)
WEIGHT = WEIGHT / 2.0  # so that the weights add to one


def _moment_tensor(strike: Array, dip: Array, rake: Array) -> Array:
    """Calculate the moment tensor of a unit double couple. Angles are in radians.

    The axes are (north, east, down). Each tensor is a row of nine values. The angles
    broadcast.
    """
    cs, ss, cd, sd = np.cos(strike), np.sin(strike), np.cos(dip), np.sin(dip)
    cr, sr = np.cos(rake), np.sin(rake)
    normal = -sd * ss, sd * cs, -cd
    slip = cr * cs + sr * cd * ss, cr * ss - sr * cd * cs, -sr * sd
    # The angles can each have their own axis.
    normal, slip = (np.stack(np.broadcast_arrays(*v), -1) for v in (normal, slip))
    couple = normal[..., :, None] * slip[..., None, :]
    return (couple + couple.swapaxes(-1, -2)).reshape(*couple.shape[:-2], 9)


def _shear_projection(azimuth: Array, takeoff: Array) -> Array:
    """Calculate the rows (SV, SH) that change a moment tensor into radiation.

    The dot product of a row and a tensor is the radiation coefficient. Angles are in
    radians, and `takeoff` is the angle from the downward vertical.
    """
    ca, sa, ct, st = np.cos(azimuth), np.sin(azimuth), np.cos(takeoff), np.sin(takeoff)
    ray = np.stack([st * ca, st * sa, ct], -1)
    sv = np.stack([ct * ca, ct * sa, -st], -1)
    sh = np.stack([-sa, ca, np.zeros_like(sa)], -1)
    motion = np.stack([sv, sh], -2)[..., :, None] * ray[..., None, None, :]
    return motion.reshape(*motion.shape[:-2], 9)


def _horizontals(
    strike: Vector,
    dip: Vector,
    rake: Vector,
    azimuth: Vector,
    takeoff: Vector,
    *,
    cone: float = CONE,
) -> Matrix:
    """Calculate the root-mean-square radiation, (source, [east, north]).

    The mean is for +-`cone` in each of the five angles, G&P (2010) eq. 11. Angles are in
    radians.
    """
    # Sources often share a mechanism, so average each different one once.
    mechanisms, which = np.unique([strike, dip, rake], axis=1, return_inverse=True)
    which = which.ravel()  # numpy 2.0 adds an axis
    offset = cone * NODE
    # One axis for each angle, (mechanism, dip, strike, rake), so that each sine and cosine
    # is worked out for 5 angles and not for all 125 sets of three.
    strikes, dips, rakes = mechanisms[..., None] + offset
    tensors = _moment_tensor(
        strikes[:, None, :, None], dips[:, :, None, None], rakes[:, None, None, :]
    ).reshape(len(strikes), -1, 9)
    share = np.kron(np.kron(WEIGHT, WEIGHT), WEIGHT)
    # The mean of T T^T for each mechanism: sum over k of share_k T_k T_k^T.
    mechanism = (share[:, None] * tensors).mT @ tensors

    takeoff_offset, azimuth_offset = (
        grid.ravel() for grid in np.meshgrid(offset, offset, indexing="ij")
    )
    azimuths = azimuth[:, None] + azimuth_offset
    sv, sh = np.moveaxis(
        _shear_projection(azimuths, takeoff[:, None] + takeoff_offset), -2, 0
    )
    cos, sin = np.cos(azimuths)[..., None], np.sin(azimuths)[..., None]
    rows = np.stack([sv * sin + sh * cos, sv * cos - sh * sin], 1)
    # The mean of (p . T)^2 is the quadratic form p^T <T T^T> p, one for each direction,
    # and then the mean of those over the directions.
    squares = np.vecdot(rows @ mechanism[which, None], rows)
    return np.sqrt(squares @ np.kron(WEIGHT, WEIGHT))


def _vertical(strike: Vector, dip: Vector, rake: Vector, takeoff: Vector) -> Vector:
    """Calculate half the mean of |SV sin(takeoff)| for each source.

    The mean includes all azimuths and the upward part of a +-40 degree cone around the
    take-off angle. Angles are in radians.
    """
    middle = (np.arange(24) + 0.5) / 24
    low = np.cos(np.maximum(takeoff - VERTICAL_CONE, np.pi / 2))[:, None]
    high = np.cos(np.minimum(takeoff + VERTICAL_CONE, np.pi))[:, None]
    cone = np.arccos(low + (high - low) * middle)[:, :, None]
    # SV = sin(2 takeoff) / 2 * upright(azimuth) + cos(2 takeoff) * oblique(azimuth)
    compass = np.column_stack([np.cos(2 * np.pi * middle), np.sin(2 * np.pi * middle)])
    tensor = _moment_tensor(strike, dip, rake).reshape(-1, 3, 3)
    # The quadratic form c^T T_h c for each source and compass direction c, where T_h is
    # the horizontal 2 by 2 block of the tensor.
    upright = np.vecdot(compass @ tensor[:, :2, :2], compass)
    upright = (upright - tensor[:, 2, 2:])[:, None]
    oblique = (tensor[:, 2, :2] @ compass.T)[:, None]
    lobes = np.sin(2 * cone) / 2 * upright + np.cos(2 * cone) * oblique
    return np.abs(lobes * np.sin(cone)).mean(axis=(1, 2)) / 2.0


def _radiation(sources: Sources, azimuth: Vector, takeoff: Vector) -> Matrix:
    """Calculate the mean radiation in a cone around each ray, (source, component)."""
    angles = np.radians([sources.strike_deg, sources.dip_deg, sources.rake_deg])
    return np.column_stack(
        [_horizontals(*angles, azimuth, takeoff), _vertical(*angles, takeoff)]
    )
