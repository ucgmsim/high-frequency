"""Theorems about the source spectrum, M / (1 + (f / f_c)^2) with M and f_c of `_brune`."""

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from ground import make_sources
from hf_simulation import sources
from hf_simulation.types import Array, Matrix, Vector

SPEED = 3.3  # km/s
RUPTURES = st.lists(
    st.tuples(
        st.floats(1e14, 1e20),  # moment, N m
        st.floats(0.01, 100.0),  # area, km^2
        st.floats(1.0, 400.0),  # stress drop, bar
        st.floats(0.3, 1.4),  # rupture speed / shear-wave speed
    ),
    min_size=1,
    max_size=6,
).map(
    lambda rows: make_sources(
        **dict(
            zip(
                (
                    "moment_n_m",
                    "area_km2",
                    "stress_drop_bars",
                    "rupture_speed_fraction",
                ),
                np.array(rows).T,
                strict=True,
            )
        )
    )
)


def brune(rupture: sources.Sources, c_alpha: float = 0.1) -> tuple[Vector, Vector]:
    """The long-period level (dyn cm) and the corner (Hz) of each source."""
    return sources._brune(rupture, np.array(SPEED), c0=2.1, c_alpha=c_alpha)


def spectrum(rupture: sources.Sources, frequency_hz: Array) -> Matrix:
    """The displacement spectrum of each source, (source, frequency)."""
    level, corner = brune(rupture)
    return level[:, None] * sources._brune_shape(frequency_hz, corner[:, None])


# --- One source: flat, then a corner, then f^-2 ---------------------------------------


@given(RUPTURES)
def test_the_spectrum_is_flat_below_the_corner(rupture: sources.Sources) -> None:
    level, corner = brune(rupture)
    for part, slack in ((0.1, 0.01), (0.01, 1e-4), (0.001, 1e-6)):
        below = spectrum(rupture, part * corner[:, None])[:, 0]
        np.testing.assert_array_less(below, level)
        np.testing.assert_allclose(below, level, rtol=slack)


@given(RUPTURES)
def test_the_spectrum_falls_as_the_inverse_square_past_the_corner(
    rupture: sources.Sources,
) -> None:
    # So acceleration, f^2 times this, is flat there: Brune's omega-squared model.
    _, corner = brune(rupture)
    for times, slack in ((10.0, 0.01), (100.0, 1e-4)):
        frequency = times * corner[:, None]
        ratio = spectrum(rupture, 2 * frequency) / spectrum(rupture, frequency)
        np.testing.assert_allclose(ratio, 1 / 4, rtol=slack)


@given(RUPTURES)
def test_the_corner_is_where_the_flat_and_falling_parts_meet(
    rupture: sources.Sources,
) -> None:
    # The low-frequency line is M, and the high-frequency line is lim f^2 S(f) / f^2.
    level, corner = brune(rupture)
    far = 1e6 * corner[:, None]
    falling = (spectrum(rupture, far) * far**2)[:, 0]
    np.testing.assert_allclose(np.sqrt(falling / level), corner, rtol=1e-9)


@given(RUPTURES)
def test_displacement_falls_and_acceleration_rises_with_frequency(
    rupture: sources.Sources,
) -> None:
    _, corner = brune(rupture)
    frequency = np.geomspace(1e-2, 1e2, 200) * corner[:, None]
    displacement = spectrum(rupture, frequency)
    assert (np.diff(displacement) < 0.0).all()
    assert (np.diff(displacement * frequency**2) > 0.0).all()


# --- What the moment, the stress drop, the size and the speed do ----------------------


@given(RUPTURES, st.floats(0.1, 10.0))
def test_a_scaled_earthquake_obeys_constant_stress_drop_scaling(
    rupture: sources.Sources, scale: float
) -> None:
    # Aki (1967): enlarge an earthquake at one stress drop, so that length goes as s, area
    # as s^2 and moment as s^3. Then its corner goes as 1 / s, so M0 goes as f_c^-3.
    level, corner = brune(rupture)
    large_level, large_corner = brune(
        make_sources(
            moment_n_m=rupture.moment_n_m * scale**3,
            area_km2=rupture.area_km2 * scale**2,
            stress_drop_bars=rupture.stress_drop_bars,
            rupture_speed_fraction=rupture.rupture_speed_fraction,
        )
    )
    np.testing.assert_allclose(large_level, level * scale**3, rtol=1e-9)
    np.testing.assert_allclose(large_corner, corner / scale, rtol=1e-9)


@given(RUPTURES, st.floats(0.1, 10.0))
def test_stress_drop_sets_only_the_high_frequencies(
    rupture: sources.Sources, scale: float
) -> None:
    level, corner = brune(rupture)
    strong_level, strong_corner = brune(
        make_sources(
            moment_n_m=rupture.moment_n_m,
            area_km2=rupture.area_km2,
            stress_drop_bars=rupture.stress_drop_bars * scale,
            rupture_speed_fraction=rupture.rupture_speed_fraction,
        )
    )
    np.testing.assert_allclose(strong_level, level)
    # The acceleration past the corner is M f_c^2.
    np.testing.assert_allclose(
        strong_level * strong_corner**2, scale * level * corner**2, rtol=1e-9
    )


@given(
    stress=st.floats(1.0, 400.0),
    side=st.floats(0.1, 10.0),
    fraction=st.floats(0.3, 1.4),
)
def test_the_rupture_crosses_a_lone_source_in_c0_over_pi_corner_periods(
    stress: float, side: float, fraction: float
) -> None:
    # The definition of c0, G&P (2010) eq. 13. It is for a source with the moment
    # stress * dl^3 that its own stress drop gives, so that Frankel's factor is 1.
    bar_km3 = 1e5 * 1e9  # Pa m^3, that is N m
    rupture = make_sources(
        moment_n_m=stress * side**3 * bar_km3,
        area_km2=side**2,
        stress_drop_bars=stress,
        rupture_speed_fraction=fraction,
    )
    level, corner = brune(rupture, c_alpha=0.0)
    crossing_s = side / (fraction * SPEED)
    assert corner[0] * crossing_s == pytest.approx(2.1 / np.pi)
    assert level[0] == pytest.approx(1e7 * rupture.moment_n_m[0])


# --- The whole rupture ----------------------------------------------------------------


@given(RUPTURES)
def test_the_long_period_power_is_at_least_the_whole_moment(
    rupture: sources.Sources,
) -> None:
    # sum m_i^2 A / a_i >= (sum m_i)^2, by Cauchy & Schwarz.
    level, _ = brune(rupture)
    whole = 1e7 * rupture.moment_n_m.sum()
    assert np.sqrt((level**2).sum()) >= whole * (1 - 1e-9)


@given(
    areas=st.lists(st.floats(0.01, 100.0), min_size=1, max_size=8),
    moment=st.floats(1e14, 1e20),
)
def test_a_uniform_rupture_has_exactly_its_moment_at_long_periods(
    areas: list[float], moment: float
) -> None:
    # The case of equality: the same moment for each square kilometre.
    area = np.array(areas)
    level, _ = brune(make_sources(area_km2=area, moment_n_m=moment * area / area.sum()))
    assert np.sqrt((level**2).sum()) == pytest.approx(1e7 * moment)


@given(
    moment=st.lists(st.floats(1e15, 1e19), min_size=1, max_size=6),
    pieces=st.lists(st.integers(1, 9), min_size=6, max_size=6),
)
def test_dividing_sources_leaves_the_summed_spectrum_alone(
    moment: list[float], pieces: list[int]
) -> None:
    # Each source is cut into its own number of pieces, so the pieces differ in size.
    count = np.array(pieces[: len(moment)])
    whole = make_sources(moment_n_m=np.array(moment))
    cut = make_sources(
        area_km2=np.repeat(4.0 / count, count),
        moment_n_m=np.repeat(moment / count, count),
    )
    frequency = np.geomspace(0.01, 50.0, 20)

    def power(rupture: sources.Sources) -> Vector:
        return (spectrum(rupture, frequency) ** 2).sum(axis=0)

    np.testing.assert_allclose(power(cut), power(whole), rtol=1e-9)


# --- The mechanism --------------------------------------------------------------------


@given(
    dip=st.floats(0.0, 90.0), rake=st.floats(-360.0, 360.0), c_alpha=st.floats(0.0, 1.0)
)
@example(dip=45.0, rake=90.0, c_alpha=0.1)
def test_the_mechanism_can_only_raise_the_corner_and_by_c_alpha_at_most(
    dip: float, rake: float, c_alpha: float
) -> None:
    angles = np.array([dip]), np.array([rake])
    lift = 1.0 / sources._corner_scale(*angles, c_alpha)[0]
    assert 1.0 <= lift <= 1.0 + c_alpha
    turned = sources._corner_scale(angles[0], angles[1] + 360.0, c_alpha)[0]
    assert turned == pytest.approx(1.0 / lift)
    if dip == 90.0 or np.sin(np.radians(rake)) < 0.0:
        assert lift == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("dip", "rake", "expected"),
    [
        (45.0, 90.0, 1 / 1.1),  # a thrust, at full strength
        (20.0, 90.0, 1 / 1.1),
        (45.0, -270.0, 1 / 1.1),  # the same rake, wrapped
        (67.5, 90.0, 1 / 1.05),
        (45.0, 45.0, 1 / 1.05),
        (90.0, 90.0, 1.0),
        (45.0, 180.0, 1.0),
        (45.0, -90.0, 1.0),  # normal faulting
    ],
)
def test_only_dipping_reverse_faults_raise_the_corner(
    dip: float, rake: float, expected: float
) -> None:
    assert sources._corner_scale(np.array(dip), np.array(rake), 0.1) == pytest.approx(
        expected
    )
