"""Noise with the spectrum and envelope of many sources at once."""

import math

import numpy as np

PEAK = 0.2  # where the window peaks, as a fraction of its length
END = 0.05  # its height at that length, as a fraction of the peak
TOLERANCE = 1e-4  # smallest singular value kept of the sources' spectra, relative


def fast_length(n: int) -> int:
    """Find a length that numpy transforms quickly.

    Parameters
    ----------
    n : int
        Number of samples needed, at least one.

    Returns
    -------
    int
        The smallest length from `n` up with no prime factor above 5.
    """
    odd = (3**i * 5**j for i in range(20) for j in range(14))
    return min(m * 2 ** max(0, math.ceil(math.log2(n / m))) for m in odd)


def window(time_s: np.ndarray, length_s: float | np.ndarray) -> np.ndarray:
    """Shape noise into a burst of shaking.

    The Saragoni & Hart (1974) envelope with unit energy, Boore (1983) eqs. 7 to 11.

    Parameters
    ----------
    time_s : np.ndarray
        Time since the window opened. The window is zero before that.
    length_s : float or np.ndarray
        Length of the window.

    Returns
    -------
    np.ndarray
        The envelope.
    """
    b = -PEAK * math.log(END) / (1.0 + PEAK * (math.log(PEAK) - 1.0))
    c = b / (PEAK * length_s)
    scale = np.sqrt((2.0 * c) ** (2.0 * b + 1.0) / math.gamma(2.0 * b + 1.0))
    time_s = np.maximum(time_s, 0.0)
    return scale * time_s**b * np.exp(-c * time_s)


def low_rank(
    spectra: np.ndarray, coarse_hz: np.ndarray, frequency_hz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Write every source's spectrum as a mixture of a few.

    The sources differ only in corner, attenuation and layer, so a few spectra span
    thousands. Both sides are scaled to a unit mean square first, which makes the error
    relative: a faint source is fitted as well as a strong one.

    Parameters
    ----------
    spectra : np.ndarray
        One spectrum in each row.
    coarse_hz : np.ndarray
        The frequencies of its columns.
    frequency_hz : np.ndarray
        The frequencies wanted.

    Returns
    -------
    weight : np.ndarray
        How much of each shared spectrum is in each source, (source, k).
    basis : np.ndarray
        The shared spectra at the frequencies wanted, (k, frequency).
    """
    level = np.sqrt((spectra**2).mean(0))
    size = np.sqrt(((spectra / level) ** 2).mean(1, keepdims=True))
    scaled = spectra / level / size
    # Only the right side is needed, and R has the same one as thousands of rows.
    _, value, right = np.linalg.svd(np.linalg.qr(scaled, mode="r"), full_matrices=False)
    rank = np.count_nonzero(value > TOLERANCE * value[0])
    right = right[:rank]
    # A singular vector's sign is arbitrary. Fixing it makes a seed give one record.
    peak = np.abs(right).argmax(1)[:, None]
    right *= np.sign(np.take_along_axis(right, peak, 1))
    x, grid = np.log(np.maximum(frequency_hz, coarse_hz[0])), np.log(coarse_hz)
    basis = np.stack([np.interp(x, grid, row) for row in right])
    basis *= np.exp(np.interp(x, grid, np.log(level)))
    return size * (scaled @ right.T), basis


def modulated_noise(
    covariance: np.ndarray, n_step: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw white Gaussian noise whose covariance varies in time.

    Parameters
    ----------
    covariance : np.ndarray
        Covariances at nodes in time, (node, component, k, k). Its square root is
        interpolated between them.
    n_step : int
        Number of samples from one node to the next.
    rng : np.random.Generator
        Source of the noise.

    Returns
    -------
    np.ndarray
        The noise, (component, k, time).
    """
    value, vector = np.linalg.eigh(covariance)
    root = vector * np.sqrt(np.maximum(value, 0.0))[..., None, :] @ vector.mT
    n_node, n_component, k, _ = root.shape
    white = rng.standard_normal((n_node - 1, n_component, n_step, k))
    part = (np.arange(n_step) / n_step)[:, None]
    noise = ((1.0 - part) * white) @ root[:-1] + (part * white) @ root[1:]
    return noise.transpose(1, 3, 0, 2).reshape(n_component, k, -1)
