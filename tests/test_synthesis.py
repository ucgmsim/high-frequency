"""Theorems about the noise: its window, its shared spectra and its covariance."""

import itertools

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from ground import NEW_ZEALAND, REAL_RUPTURES, real_rupture
from hf_simulation import medium, simulation, sources, synthesis
from hf_simulation.types import Array4D, Matrix, Vector


def small_integers(shape: tuple[int, ...]) -> st.SearchStrategy[Matrix]:
    """Matrices of small integers, which are often singular."""
    size = int(np.prod(shape))
    return st.lists(st.integers(-3, 3), min_size=size, max_size=size).map(
        lambda values: np.array(values, float).reshape(shape)
    )


# --- Window ---------------------------------------------------------------------------


@given(length=st.floats(0.5, 300.0))
def test_the_window_has_unit_energy_and_boores_shape(length: float) -> None:
    time, step = np.linspace(0.0, 4.0 * length, 40_001, retstep=True)
    envelope = synthesis._window(time, length)
    assert (envelope**2).sum() * step == pytest.approx(1.0, rel=1e-3)
    assert time[envelope.argmax()] == pytest.approx(0.2 * length, rel=1e-2)
    assert envelope[10_000] == pytest.approx(0.05 * envelope.max(), rel=1e-3)


# --- Transform length -----------------------------------------------------------------


def is_smooth(n: int) -> bool:
    """Whether 2, 3 and 5 are the only prime factors."""
    for prime in (2, 3, 5):
        while n % prime == 0:
            n //= prime
    return n == 1


@given(n=st.integers(1, 1_000_000))
@example(n=1)
@example(n=8193)  # one more than a power of two
@example(n=1_000_000)
def test_a_fast_length_is_the_next_with_no_prime_factor_above_five(n: int) -> None:
    assert synthesis._fast_length(n) == next(filter(is_smooth, itertools.count(n)))


# --- Shared spectra -------------------------------------------------------------------


@pytest.mark.parametrize("name", REAL_RUPTURES)
@pytest.mark.parametrize("offset_deg", [0.05, 1.5])  # above the fault, and 150 km off
@pytest.mark.parametrize("n", [4000, 40_000])  # records of 40 s and 400 s
def test_a_few_spectra_stand_for_every_source_of_a_real_rupture(
    name: str, offset_deg: float, n: int
) -> None:
    rupture = real_rupture(name)
    station = medium.Station(
        rupture.longitude_deg.mean() + offset_deg,
        rupture.latitude_deg.mean(),
        kappa_s=0.045,
        q_exponent=0.6,
    )
    speed, _ = NEW_ZEALAND.properties_at(rupture)
    _, corner = sources._brune(rupture, speed, c0=2.1, c_alpha=0.1)
    t_star = NEW_ZEALAND.trace(rupture, station).t_star_s

    def spectra(frequency: Vector) -> Matrix:
        return simulation._spectra(
            rupture, NEW_ZEALAND, station, corner, t_star, frequency
        )

    record = np.fft.rfftfreq(n, 0.01)[1:]
    coarse = np.geomspace(record[0], record[-1], synthesis.COARSE)
    # Every low frequency, where the spectra bend, and some of the thousands above them.
    fine = np.concatenate([record[:400], record[400::20]])
    weight, basis = synthesis._low_rank(spectra(coarse), coarse, fine)
    assert len(basis) <= 14  # as PHYSICS.md says, for up to 2,419 sources
    # The error is against a typical source, because a source far below the others at some
    # frequency adds nothing there.
    exact = spectra(fine)
    typical = np.sqrt(np.square(exact).mean(axis=0))
    np.testing.assert_allclose(weight @ basis / typical, exact / typical, atol=2e-3)


@given(
    logs=st.integers(1, 12).flatmap(  # fewer sources than frequencies, and more
        lambda n_source: st.lists(
            st.lists(st.floats(-5.0, 5.0), min_size=8, max_size=8),
            min_size=n_source,
            max_size=n_source,
        )
    )
)
def test_the_shared_spectra_hold_any_sources_to_the_tolerance(
    logs: list[list[float]],
) -> None:
    # Eckart & Young: the squares of the singular values that are left out add up to the
    # squared error. Each is below TOLERANCE times the largest, whose square is at most
    # the sum of all the squares, one for each source and frequency. So the mean square
    # error is at most TOLERANCE^2 times the number left out. This is where the frequencies
    # that are given are also the ones that are asked for, so nothing is interpolated. It
    # holds for any positive spectra at all. That so few are kept does not. It is a
    # property of real spectra, which the test above measures.
    spectra = np.exp(logs)
    frequency = np.geomspace(0.1, 50.0, 8)
    weight, basis = synthesis._low_rank(spectra, frequency, frequency)
    level = np.sqrt(np.square(spectra).mean(axis=0))
    size = np.sqrt(np.square(spectra / level).mean(axis=1, keepdims=True))
    error = (weight @ basis - spectra) / level / size
    dropped = min(spectra.shape) - len(basis)
    bound = synthesis.TOLERANCE * np.sqrt(dropped)
    assert np.sqrt(np.square(error).mean()) <= bound + 1e-12


# --- Covariance -----------------------------------------------------------------------


@given(data=st.data(), n_source=st.integers(1, 5), k=st.integers(1, 4))
def test_the_noise_has_the_power_of_every_source_at_each_time_and_frequency(
    data: st.DataObject, n_source: int, k: int
) -> None:
    # Filter the noise with the shared spectra B, and at frequency f and time t its power is
    # B(f)^T C(t) B(f). That must be the sum of what each source has: its window squared,
    # its amplitude squared, and its own spectrum squared, sum_k c_ik B_k(f).
    power = np.abs(data.draw(small_integers((3, n_source))))
    amplitude = data.draw(small_integers((n_source, 2)))
    weight = data.draw(small_integers((n_source, k)))
    basis = data.draw(small_integers((k, 6)))
    covariance = synthesis._covariance(power, amplitude, weight)
    assert covariance.shape == (3, 2, k, k)
    for node, component, line in np.ndindex(3, 2, 6):
        shared = basis[:, line] @ covariance[node, component] @ basis[:, line]
        alone = sum(
            power[node, i]
            * amplitude[i, component] ** 2
            * sum(weight[i, j] * basis[j, line] for j in range(k)) ** 2
            for i in range(n_source)
        )
        assert shared == pytest.approx(alone, abs=1e-9)


@st.composite
def square_roots(draw: st.DrawFn) -> Array4D:
    """Symmetric square roots of covariances, (node, component, k, k), some singular."""
    n_node, n_component, k = (
        draw(st.integers(*limits)) for limits in ((2, 4), (1, 3), (1, 4))
    )
    factor = draw(small_integers((n_node, n_component, k, k)))
    return factor @ factor.mT


@given(root=square_roots(), n_step=st.integers(1, 5))
@example(
    root=np.array([[[[2.0, 1.0], [1.0, 1.0]]], [[[0.5, -0.4], [-0.4, 1.0]]]]), n_step=4
)
def test_modulated_noise_has_exactly_the_covariance_asked_for(
    root: Array4D, n_step: int
) -> None:
    # `_modulate` is linear in the white noise, so x = L z. The covariance of z is the
    # identity, so that of x is L L^T. Unit vectors for z give the columns of L, so this
    # needs no random draws and no statistical tolerance.
    n_node, n_component, k, _ = root.shape
    covariance = root @ root
    shape = (n_node - 1, n_component, n_step, k)
    columns = np.stack(
        [
            synthesis._modulate(unit.reshape(shape), covariance)
            for unit in np.eye(int(np.prod(shape)))
        ],
        axis=-1,
    )
    n_time = (n_node - 1) * n_step
    assert columns.shape[:3] == (n_component, k, n_time)
    flat = columns.transpose(0, 2, 1, 3).reshape(n_component * n_time * k, -1)
    got = (flat @ flat.T).reshape(n_component, n_time, k, n_component, n_time, k)
    for component, time in np.ndindex(n_component, n_time):
        # The root is halfway from one node to the next at the middle, and so on.
        node, step = divmod(time, n_step)
        part = step / n_step
        between = (1 - part) * root[node, component] + part * root[node + 1, component]
        expected = np.zeros((k, n_component, n_time, k))
        expected[:, component, time] = between @ between
        # Zero everywhere else: other components and other times are independent.
        np.testing.assert_allclose(
            got[component, time], expected, atol=1e-6 * (1.0 + np.abs(root).max() ** 2)
        )
