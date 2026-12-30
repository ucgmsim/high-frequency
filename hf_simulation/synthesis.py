"""Noise with the spectra and windows of many sources."""

import math

import numpy as np

from hf_simulation.types import Array, Array3D, Array4D, Matrix, Vector

PEAK = 0.2  # where the window peaks, as a fraction of its length
END = 0.05  # its height at that length, as a fraction of the peak
COARSE = 300  # frequencies at which the sources' spectra are worked out
TOLERANCE = 1e-4  # smallest singular value kept of the sources' spectra, relative


def _fast_length(n: int) -> int:
    """Find the smallest number, `n` or larger, with no prime factor larger than 5.

    The FFT is fast for these lengths.
    """
    odd = (3**i * 5**j for i in range(20) for j in range(14))
    return min(m * 2 ** max(0, math.ceil(math.log2(n / m))) for m in odd)


def _window(time_s: Array, length_s: float | Vector) -> Array:
    """Calculate the Saragoni & Hart (1974) window, Boore (1983) eqs. 7 to 11.

    The window has unit energy. It is zero for negative times.
    """
    b = -PEAK * math.log(END) / (1.0 + PEAK * (math.log(PEAK) - 1.0))
    c = b / (PEAK * length_s)
    scale = np.sqrt((2.0 * c) ** (2.0 * b + 1.0) / math.gamma(2.0 * b + 1.0))
    time_s = np.maximum(time_s, 0.0)
    return scale * time_s**b * np.exp(-c * time_s)


def _low_rank(
    spectra: Matrix, coarse_hz: Vector, frequency_hz: Vector
) -> tuple[Matrix, Matrix]:
    """Write the spectra of all sources as sums of a small number of shared spectra.

    The input is (source, frequency). The output is the quantity of each shared spectrum
    in each source, (source, k), and the shared spectra, (k, frequency).
    """
    # The goal is one Fourier transform for each shared spectrum. The usual method needs
    # one for each source, because each source has its own spectrum, and a large rupture
    # has thousands of sources.
    #
    # The structure is that the spectra are nearly dependent. They are smooth curves of
    # the same family, and differ only in corner frequency, t* and site gain. So the
    # matrix of spectra has singular values that fall very quickly, and 5 to 14 singular
    # vectors span its rows to about 0.2%. The vectors are smooth too, so `COARSE` frequencies
    # are sufficient to find them, and interpolation gives the rest.
    #
    # An SVD minimizes the absolute error, but the spectra cover many decades. Divide each
    # frequency by its typical level and each source by its size, so that the error is
    # relative and is the same for weak and strong sources.
    level = np.sqrt((spectra**2).mean(0))
    size = np.sqrt(((spectra / level) ** 2).mean(1, keepdims=True))
    scaled = spectra / level / size
    # The squares of the singular values are the eigenvalues of both scaled^T scaled and
    # scaled scaled^T, smallest first. Use the smaller of the two, because a rupture can
    # have one source or thousands. The first has the right singular vectors, and the second
    # has the left ones, u, which give v = scaled^T u / value. The values that are kept are
    # far above rounding.
    few = len(scaled) < len(coarse_hz)
    square, vector = np.linalg.eigh(scaled @ scaled.T if few else scaled.T @ scaled)
    kept = square > TOLERANCE**2 * square[-1]
    right = vector.T[kept]
    if few:
        right = right @ scaled / np.sqrt(square[kept])[:, None]
    right = right[::-1]
    # A singular vector's sign is arbitrary. Fixing it makes a seed give one record.
    peak = np.abs(right).argmax(1)[:, None]
    right *= np.sign(np.take_along_axis(right, peak, 1))
    x, grid = np.log(np.maximum(frequency_hz, coarse_hz[0])), np.log(coarse_hz)
    basis = np.stack([np.interp(x, grid, row) for row in right])
    basis *= np.exp(np.interp(x, grid, np.log(level)))
    # The rows of `right` are orthonormal, so this product projects each source on them.
    return size * (scaled @ right.T), basis


def _covariance(power: Matrix, amplitude: Matrix, weight: Matrix) -> Array4D:
    """Calculate the covariance of the noise into the shared spectra.

    `power` is the square of each source's window, (node, source). `amplitude` is
    (source, component) and `weight` is (source, k). The output is
    (node, component, k, k).
    """
    # Source i gives a_ic w_i(t) sum_k c_ik B_k, with its own white noise. The sources are
    # independent, so their covariances add:
    #     C_c(t) = sum_i w_i(t)^2 a_ic^2 c_i c_i^T
    # First the outer product for each source and component, then a matrix product over
    # the sources, with the last three axes as one.
    outer = weight[:, None, :, None] * weight[:, None, None, :]
    products = (amplitude**2)[:, :, None, None] * outer
    covariance = power @ products.reshape(len(power.T), -1)
    return covariance.reshape(len(power), *products.shape[1:])


def _modulate(white: Array4D, covariance: Array4D) -> Array3D:
    """Give white noise a covariance that changes with time.

    `covariance` is (node, component, k, k). `white` is (node - 1, component, step, k),
    the independent standard normal values between each pair of nodes. The output is
    (component, k, time). It is linear in `white`. Its covariance is `covariance` at each
    node, and the square root is interpolated between them.
    """
    value, vector = np.linalg.eigh(covariance)
    # V sqrt(D) V^T, the symmetric square root. It changes smoothly with time, which a
    # Cholesky factor of a singular matrix does not.
    root = vector * np.sqrt(np.maximum(value, 0.0))[..., None, :] @ vector.mT
    n_component, n_step, k = white.shape[1:]
    part = (np.arange(n_step) / n_step)[:, None]
    noise = ((1.0 - part) * white) @ root[:-1] + (part * white) @ root[1:]
    return noise.transpose(1, 3, 0, 2).reshape(n_component, k, -1)
