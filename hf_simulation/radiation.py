"""How strongly a double couple radiates towards a station."""

import numpy as np

from hf_simulation.sources import Sources

CONE = np.radians(45.0)  # half-width of the horizontals' average, G&P (2010)
VERTICAL_CONE = np.radians(40.0)
NODE, WEIGHT = np.polynomial.legendre.leggauss(5)
NODE, WEIGHT = CONE * NODE, WEIGHT / 2.0


def moment_tensor(strike: np.ndarray, dip: np.ndarray, rake: np.ndarray) -> np.ndarray:
    """Build the tensor of a unit double couple.

    Parameters
    ----------
    strike : np.ndarray
        Strikes, in radians.
    dip : np.ndarray
        Dips, in radians.
    rake : np.ndarray
        Rakes, in radians.

    Returns
    -------
    np.ndarray
        Tensors in (north, east, down), each flattened to nine entries.
    """
    cs, ss, cd, sd = np.cos(strike), np.sin(strike), np.cos(dip), np.sin(dip)
    cr, sr = np.cos(rake), np.sin(rake)
    normal = np.stack([-sd * ss, sd * cs, -cd], -1)
    slip = np.stack([cr * cs + sr * cd * ss, cr * ss - sr * cd * cs, -sr * sd], -1)
    couple = normal[..., :, None] * slip[..., None, :]
    return (couple + couple.swapaxes(-1, -2)).reshape(*couple.shape[:-2], 9)


def shear_projection(azimuth: np.ndarray, takeoff: np.ndarray) -> np.ndarray:
    """Find what a moment tensor radiates as shear waves in each direction.

    Parameters
    ----------
    azimuth : np.ndarray
        Azimuths, in radians.
    takeoff : np.ndarray
        Angles from straight down, in radians. The same shape as `azimuth`.

    Returns
    -------
    np.ndarray
        Rows (SV, SH) that dot with a flattened tensor to give the radiation coefficients.
    """
    ca, sa, ct, st = np.cos(azimuth), np.sin(azimuth), np.cos(takeoff), np.sin(takeoff)
    ray = np.stack([st * ca, st * sa, ct], -1)
    sv = np.stack([ct * ca, ct * sa, -st], -1)
    sh = np.stack([-sa, ca, np.zeros_like(sa)], -1)
    motion = np.stack([sv, sh], -2)[..., :, None] * ray[..., None, None, :]
    return motion.reshape(*motion.shape[:-2], 9)


def radiation(sources: Sources, azimuth: np.ndarray, takeoff: np.ndarray) -> np.ndarray:
    """Average each source's radiation over a cone about its ray.

    A horizontal takes the root mean square over +-45 degrees in strike, dip, rake,
    azimuth and take-off (G&P 2010, eq. 11). Radiation is linear in the moment tensor, so
    the mean square is a contraction of two second moments: one of the mechanism, one of
    the direction. Both are trigonometric polynomials, which Gauss-Legendre nodes sum to
    five digits. The vertical is half the mean |SV sin(takeoff)| over all azimuths and
    the upgoing part of a +-40 degree cone.

    Parameters
    ----------
    sources : Sources
        The rupture.
    azimuth : np.ndarray
        Azimuth to the station from each source, in radians.
    takeoff : np.ndarray
        Take-off angle of each ray from straight down, in radians.

    Returns
    -------
    np.ndarray
        Coefficients, one row for each source and one column for each component.
    """
    # Sources often share a mechanism, so average each different one once.
    angles = np.radians([sources.strike_deg, sources.dip_deg, sources.rake_deg])
    mechanisms, which = np.unique(angles, axis=1, return_inverse=True)
    strike, dip, rake = mechanisms[..., None]
    which = which.ravel()  # numpy 2.0 adds an axis
    ds, dd, dr = (grid.ravel() for grid in np.meshgrid(NODE, NODE, NODE))
    tensors = moment_tensor(strike + ds, dip + dd, rake + dr)
    cube = np.einsum("i,j,k", WEIGHT, WEIGHT, WEIGHT).ravel()
    mechanism = np.einsum("k,nki,nkj->nij", cube, tensors, tensors, optimize=True)

    da, dt = (grid.ravel() for grid in np.meshgrid(NODE, NODE))
    az = azimuth[:, None] + da
    sv, sh = np.moveaxis(shear_projection(az, takeoff[:, None] + dt), -2, 0)
    cos, sin = np.cos(az)[..., None], np.sin(az)[..., None]
    pair = np.stack([sv * sin + sh * cos, sv * cos - sh * sin], 1)
    both = np.kron(WEIGHT, WEIGHT)
    square = np.einsum("k,ncki,ncki->nc", both, pair @ mechanism[which, None], pair)

    middle = (np.arange(24) + 0.5) / 24
    low = np.cos(np.maximum(takeoff - VERTICAL_CONE, np.pi / 2))[:, None]
    high = np.cos(np.minimum(takeoff + VERTICAL_CONE, np.pi))[:, None]
    cone = np.arccos(low + (high - low) * middle)[:, :, None]
    # SV = sin(2 takeoff) / 2 * upright(azimuth) + cos(2 takeoff) * oblique(azimuth)
    compass = np.stack([np.cos(2 * np.pi * middle), np.sin(2 * np.pi * middle)])
    tensor = moment_tensor(strike, dip, rake).reshape(-1, 3, 3)[which]
    upright = np.einsum("ia,nij,ja->na", compass, tensor[:, :2, :2], compass)
    upright = (upright - tensor[:, 2, 2:])[:, None]
    oblique = (tensor[:, 2, :2] @ compass)[:, None]
    lobes = np.sin(2 * cone) / 2 * upright + np.cos(2 * cone) * oblique
    vertical = np.abs(lobes * np.sin(cone)).mean(axis=(1, 2)) / 2.0
    return np.column_stack([np.sqrt(square), vertical])
