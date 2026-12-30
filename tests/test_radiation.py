"""A proof of the radiation, in steps.

The lemmas show that the moment tensor and the projection are right without reading them:
the tensor is the one that a described fault has, and the projection keeps the energy that
a double couple radiates. The theorems then hold for the averages that the code uses.
"""

from typing import Any

import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from ground import make_sources
from hf_simulation import radiation
from hf_simulation.types import Array, Matrix, Vector

ANGLE = st.floats(-np.pi, np.pi)
DIP = st.floats(0.0, np.pi / 2)
UPWARD = st.floats(np.pi / 2, np.pi)  # take-off angles of rays that leave upwards
NORTH, EAST, DOWN = np.eye(3)

FAULTS = {
    "strike-slip": (40.0, 90.0, 180.0),
    "thrust": (220.0, 30.0, 90.0),
    "normal": (310.0, 60.0, -90.0),
    "oblique": (75.0, 50.0, 120.0),
}


def tensor(strike: float, dip: float, rake: float) -> Matrix:
    """The code's moment tensor, on axes (north, east, down)."""
    return radiation._moment_tensor(*map(np.array, (strike, dip, rake))).reshape(3, 3)


def turn(axis: Vector, angle: float) -> Matrix:
    """The right-handed rotation by an angle about an axis (Rodrigues)."""
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def fault(strike: float, dip: float, rake: float) -> tuple[Vector, Vector]:
    """The normal and the slip of the hanging wall, from the definition of the angles.

    Start with a flat fault, whose upper side slips north. Turn the slip anticlockwise by
    the rake, seen from above. Tip the east side down by the dip. Turn the whole clockwise
    by the strike.
    """
    whole = turn(DOWN, strike) @ turn(NORTH, dip)
    return whole @ -DOWN, whole @ turn(DOWN, -rake) @ NORTH


def rays(azimuth: Array, takeoff: Array) -> Array:
    """Unit vectors along each ray."""
    sin = np.sin(takeoff)
    return np.stack(
        [sin * np.cos(azimuth), sin * np.sin(azimuth), np.cos(takeoff)], axis=-1
    )


def aki_richards(
    strike: Array, dip: Array, rake: Array, azimuth: Array, takeoff: Array
) -> tuple[Array, Array]:
    """SV and SH from Quantitative Seismology, 2nd ed., eqs. 4.90 and 4.91."""
    sin, cos, phi = np.sin, np.cos, azimuth - strike
    sv = (
        sin(rake) * cos(2 * dip) * cos(2 * takeoff) * sin(phi)
        - cos(rake) * cos(dip) * cos(2 * takeoff) * cos(phi)
        + 0.5 * cos(rake) * sin(dip) * sin(2 * takeoff) * sin(2 * phi)
        - 0.5 * sin(rake) * sin(2 * dip) * sin(2 * takeoff) * (1 + sin(phi) ** 2)
    )
    sh = (
        cos(rake) * cos(dip) * cos(takeoff) * sin(phi)
        + cos(rake) * sin(dip) * sin(takeoff) * cos(2 * phi)
        + sin(rake) * cos(2 * dip) * cos(takeoff) * cos(phi)
        - 0.5 * sin(rake) * sin(2 * dip) * sin(takeoff) * sin(2 * phi)
    )
    return sv, sh


def horizontals(*angles: float, **settings: float) -> Vector:
    """The code's mean for one source: east and north."""
    return radiation._horizontals(*(np.array([a]) for a in angles), **settings)[0]


def vertical(strike: float, dip: float, rake: float, takeoff: float) -> float:
    """The code's vertical value for one source."""
    angles = (np.array([a]) for a in (strike, dip, rake, takeoff))
    return radiation._vertical(*angles)[0]


# --- Lemmas: the moment tensor --------------------------------------------------------


@given(strike=ANGLE, dip=DIP, rake=ANGLE)
def test_the_tensor_is_the_couple_of_the_fault_it_describes(
    strike: float, dip: float, rake: float
) -> None:
    normal, slip = fault(strike, dip, rake)
    couple = np.outer(normal, slip)
    np.testing.assert_allclose(tensor(strike, dip, rake), couple + couple.T, atol=1e-12)


@given(strike=ANGLE, dip=DIP, rake=ANGLE)
def test_the_tensor_is_a_pure_unit_double_couple(
    strike: float, dip: float, rake: float
) -> None:
    # Eigenvalues 1, 0 and -1: no change of volume, and no part that is not a couple.
    values = np.linalg.eigvalsh(tensor(strike, dip, rake))
    np.testing.assert_allclose(values, [-1.0, 0.0, 1.0], atol=1e-12)


@given(strike=ANGLE, dip=DIP, rake=ANGLE)
def test_slip_adds_as_a_vector(strike: float, dip: float, rake: float) -> None:
    along, up = tensor(strike, dip, 0.0), tensor(strike, dip, np.pi / 2)
    np.testing.assert_allclose(
        tensor(strike, dip, rake), np.cos(rake) * along + np.sin(rake) * up, atol=1e-12
    )


# --- Lemmas: the projection -----------------------------------------------------------


@given(strike=ANGLE, dip=DIP, rake=ANGLE, azimuth=ANGLE, takeoff=UPWARD)
@example(*np.radians([40.0, 60.0, 120.0]), 0.3, 2.0)
def test_radiation_is_aki_and_richards(
    strike: float, dip: float, rake: float, azimuth: float, takeoff: float
) -> None:
    np.testing.assert_allclose(
        radiation._shear_projection(np.array(azimuth), np.array(takeoff))
        @ tensor(strike, dip, rake).ravel(),
        aki_richards(*map(np.array, (strike, dip, rake, azimuth, takeoff))),
        atol=1e-12,
    )


@given(strike=ANGLE, dip=DIP, rake=ANGLE, azimuth=ANGLE, takeoff=UPWARD)
def test_sv_and_sh_hold_all_the_motion_across_the_ray(
    strike: float, dip: float, rake: float, azimuth: float, takeoff: float
) -> None:
    # The far-field motion is M r. Its part along r is the P wave, and Pythagoras gives
    # the rest to S.
    moment = tensor(strike, dip, rake)
    ray = rays(np.array(azimuth), np.array(takeoff))
    shear = radiation._shear_projection(np.array(azimuth), np.array(takeoff))
    s_wave = shear @ moment.ravel()
    p_wave = ray @ moment @ ray
    assert (s_wave**2).sum() + p_wave**2 == pytest.approx(((moment @ ray) ** 2).sum())
    assert (s_wave**2).sum() <= 1.0 + 1e-12  # S is at most as strong as the couple


@given(strike=ANGLE, dip=DIP, rake=ANGLE)
def test_shear_waves_carry_two_fifths_over_the_focal_sphere(
    strike: float, dip: float, rake: float
) -> None:
    # The mean square over all directions is 2/5 for S, for any double couple. Its root is
    # the 0.63 of Boore & Boatwright (1984). The rule below is exact for this polynomial.
    cosine, share = np.polynomial.legendre.leggauss(8)
    azimuth = np.arange(16) * np.pi / 8
    grid = np.meshgrid(azimuth, np.arccos(cosine), indexing="ij")
    shear = radiation._shear_projection(*grid)
    s_wave = shear @ tensor(strike, dip, rake).ravel()
    mean = ((s_wave**2).sum(-1).mean(0) * share / 2).sum()
    assert mean == pytest.approx(2 / 5)


@given(strike=ANGLE, dip=DIP, rake=ANGLE, azimuth=ANGLE, takeoff=UPWARD, angle=ANGLE)
def test_only_the_angle_between_the_ray_and_the_strike_matters(
    strike: float, dip: float, rake: float, azimuth: float, takeoff: float, angle: float
) -> None:
    def shear(turned: float) -> Vector:
        rows = radiation._shear_projection(
            np.array(azimuth + turned), np.array(takeoff)
        )
        return rows @ tensor(strike + turned, dip, rake).ravel()

    np.testing.assert_allclose(shear(angle), shear(0.0), atol=1e-12)


@given(strike=ANGLE, dip=DIP, rake=ANGLE)
def test_the_fault_and_the_auxiliary_plane_radiate_alike(
    strike: float, dip: float, rake: float
) -> None:
    # The auxiliary plane has the slip for its normal, and slips along the normal. No
    # record of the far field can tell the two apart.
    normal, slip = fault(strike, dip, rake)
    if slip @ DOWN > 0.0:  # name the plane by its upper side
        normal, slip = -normal, -slip
    other_dip = float(np.arccos(np.clip(-slip @ DOWN, -1.0, 1.0)))
    assume(np.sin(other_dip) > 1e-3)  # a flat plane has no strike
    other_strike = float(np.arctan2(-slip @ NORTH, slip @ EAST))
    along = np.cos(other_strike) * NORTH + np.sin(other_strike) * EAST
    up_dip = np.cross(slip, along)
    up_dip *= -np.sign(up_dip @ DOWN)
    other_rake = float(np.arctan2(normal @ up_dip, normal @ along))
    np.testing.assert_allclose(
        tensor(other_strike, other_dip, other_rake),
        tensor(strike, dip, rake),
        atol=1e-9,
    )
    # The vertical value depends on the tensor alone, so it inherits this. The horizontal
    # values do not. They average over the angles of the plane that is given, and +-45
    # degrees about one plane is a different set of mechanisms from +-45 about the other.
    assert vertical(other_strike, other_dip, other_rake, 2.5) == pytest.approx(
        vertical(strike, dip, rake, 2.5), abs=1e-9
    )


# --- Theorems: the horizontal average -------------------------------------------------


@given(strike=ANGLE, dip=DIP, rake=ANGLE, azimuth=ANGLE, takeoff=UPWARD)
@example(*np.radians([40.0, 60.0, 120.0]), 0.3, 2.0)
def test_the_average_tends_to_the_exact_pattern_as_the_cone_closes(
    strike: float, dip: float, rake: float, azimuth: float, takeoff: float
) -> None:
    angles = strike, dip, rake, azimuth, takeoff
    sv, sh = aki_richards(*map(np.array, angles))
    exact = [
        sv * np.sin(azimuth) + sh * np.cos(azimuth),
        sv * np.cos(azimuth) - sh * np.sin(azimuth),
    ]
    # The mean of a smooth function over +-c differs from its middle by order c^2.
    for cone in (1e-1, 1e-2, 1e-3):
        mean = horizontals(*angles, cone=cone)
        np.testing.assert_allclose(mean**2, np.square(exact), atol=10 * cone**2)


@settings(max_examples=25, deadline=None)
@given(
    strike=ANGLE,
    dip=DIP,
    rake=ANGLE,
    azimuth=ANGLE,
    takeoff=UPWARD,
    seed=st.integers(0),
)
@example(*np.radians(FAULTS["strike-slip"]), 0.3, 1.7, 0)
@example(*np.radians(FAULTS["thrust"]), -2.0, 2.3, 0)
@example(*np.radians(FAULTS["normal"]), 1.2, 3.1, 0)
@example(*np.radians(FAULTS["oblique"]), 2.8, 2.0, 0)
def test_the_average_is_what_random_draws_estimate(
    strike: float, dip: float, rake: float, azimuth: float, takeoff: float, seed: int
) -> None:
    # The mean that G&P (2010) eq. 11 asks for, by Monte Carlo over the published pattern.
    angles = np.array([strike, dip, rake, azimuth, takeoff])
    offset = np.random.default_rng(seed).uniform(-np.pi / 4, np.pi / 4, (5, 100_000))
    drawn = angles[:, None] + offset
    sv, sh = aki_richards(*drawn)
    sin, cos = np.sin(drawn[3]), np.cos(drawn[3])
    squares = np.square([sv * sin + sh * cos, sv * cos - sh * sin])
    error = squares.std(axis=1) / np.sqrt(squares.shape[1])
    found = horizontals(*angles) ** 2
    # Five standard errors, and 1e-4 for the five-point rule in each angle.
    np.testing.assert_array_less(np.abs(found - squares.mean(axis=1)), 5 * error + 1e-4)


@given(strike=ANGLE, dip=DIP, rake=ANGLE, azimuth=ANGLE, takeoff=UPWARD, angle=ANGLE)
def test_turning_everything_moves_energy_between_east_and_north_only(
    strike: float, dip: float, rake: float, azimuth: float, takeoff: float, angle: float
) -> None:
    def squares(turned: float) -> Vector:
        return horizontals(strike + turned, dip, rake, azimuth + turned, takeoff) ** 2

    before = squares(0.0)
    assert squares(angle).sum() == pytest.approx(before.sum())
    np.testing.assert_allclose(squares(np.pi / 2), before[::-1], atol=1e-12)
    np.testing.assert_allclose(squares(np.pi), before, atol=1e-12)
    assert before.sum() <= 1.0  # a mean of S^2, which is 1 at most


# --- Theorems: the vertical average ---------------------------------------------------


@given(strike=ANGLE, dip=DIP, rake=ANGLE, takeoff=UPWARD, angle=ANGLE)
def test_the_vertical_value_does_not_depend_on_direction(
    strike: float, dip: float, rake: float, takeoff: float, angle: float
) -> None:
    # It is a mean over all azimuths, so the strike cannot matter. The code takes that mean
    # at 24 azimuths, which is six in each lobe of |sin(2 phi)|. The midpoint sum
    # of such a lobe is up to a / sin(a) times its mean, with a half the spacing in
    # 2 phi, 15 degrees, and down to a / tan(a) times: 1.2% high to 2.3% low.
    before = vertical(strike, dip, rake, takeoff)
    after = vertical(strike + angle, dip, rake, takeoff)
    assert after == pytest.approx(before, rel=0.036)
    assert 0.0 <= before <= 0.5


@given(strike=ANGLE, takeoff=UPWARD)
def test_the_vertical_value_of_a_vertical_strike_slip_fault(
    strike: float, takeoff: float
) -> None:
    # Here SV = sin(i) cos(i) sin(2 phi). The mean of |sin(2 phi)| is 2 / pi. With
    # u = cos(i) uniform over the cone, the mean of sin(i)^2 |cos(i)| is that of
    # (1 - u^2) |u|, whose integral is u^2 / 2 - u^4 / 4.
    u = np.cos(np.clip([takeoff + 0.6981317, takeoff - 0.6981317], np.pi / 2, np.pi))
    integral = u**2 / 2 - u**4 / 4
    expected = (integral[0] - integral[1]) / np.abs(u[1] - u[0]) * (2 / np.pi) / 2
    # The bounds are from the 24 azimuths, as above, and 0.1% for the 24 take-off angles.
    ratio = vertical(strike, np.pi / 2, 0.0, takeoff) / expected
    assert 0.976 <= ratio <= 1.013


@pytest.mark.parametrize("name", FAULTS)
def test_the_vertical_average_is_what_random_draws_estimate(name: str) -> None:
    # The cone keeps only its upward part, and its directions are uniform on the sphere.
    strike, dip, rake = np.radians(FAULTS[name])
    turns, heights = np.random.default_rng(0).random((2, 400_000))
    for takeoff in (1.7, 2.3, 3.1):
        near = np.cos(max(takeoff - np.radians(40), np.pi / 2))
        far = np.cos(min(takeoff + np.radians(40), np.pi))
        angle = np.arccos(near + (far - near) * heights)
        sv, _ = aki_richards(strike, dip, rake, 2 * np.pi * turns, angle)
        expected = np.mean(np.abs(sv * np.sin(angle))) / 2
        assert vertical(strike, dip, rake, takeoff) == pytest.approx(expected, rel=0.01)


# --- Theorems: both -------------------------------------------------------------------


@given(strike=ANGLE, dip=DIP, rake=ANGLE, azimuth=ANGLE, takeoff=UPWARD)
def test_reversing_the_slip_changes_only_the_sign(
    strike: float, dip: float, rake: float, azimuth: float, takeoff: float
) -> None:
    # The averages hold no sign, so they are the same.
    np.testing.assert_allclose(
        horizontals(strike, dip, rake + np.pi, azimuth, takeoff),
        horizontals(strike, dip, rake, azimuth, takeoff),
        atol=1e-9,
    )
    assert vertical(strike, dip, rake + np.pi, takeoff) == pytest.approx(
        vertical(strike, dip, rake, takeoff)
    )


@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from(sorted(FAULTS)), st.floats(-3.0, 3.0), st.floats(1.6, 3.1)
        ),
        min_size=1,
        max_size=6,
    )
)
def test_each_source_radiates_as_if_it_were_alone(rows: list[Any]) -> None:
    # The code averages each distinct mechanism once, and must give it back to its sources.
    names, azimuth, takeoff = zip(*rows, strict=True)
    strike, dip, rake = np.transpose([FAULTS[name] for name in names])
    together = radiation._radiation(
        make_sources(strike_deg=strike, dip_deg=dip, rake_deg=rake),
        np.array(azimuth),
        np.array(takeoff),
    )
    for row, name, *ray in zip(together, names, azimuth, takeoff, strict=True):
        angles = np.radians(FAULTS[name])
        alone = [*horizontals(*angles, *ray), vertical(*angles, ray[1])]
        np.testing.assert_allclose(row, alone, atol=1e-12)
