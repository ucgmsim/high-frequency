"""Wrong dtypes and dimensions are rejected with an error naming the argument.

pyo3-numpy only accepts an array whose dtype and number of dimensions match exactly, and
otherwise raises ``TypeError: 'ndarray' object is not an instance of 'ndarray'`` — which
names neither the argument nor the expected type. These pin the Python-side checks that
run first.
"""

import re

import numpy as np
import pytest

from hf_simulation import (
    FaultSegment,
    HfConfig,
    RecordParameters,
    RuptureVelocity,
    Simulator,
    SlipModel,
    SourceParameters,
    VelocityModel1D,
    station_seeds,
)
from hf_simulation import _hf_simulation as extension

GRIDS = ("moment_n_m", "rise_time_s", "rupture_time_s", "stress_drop_bars")
FLOAT32_LAYERS = ("thickness_km", "quality_factor_p", "quality_factor_s")
FLOAT64_LAYERS = ("vp_km_s", "vsh_km_s", "density_g_cm3")
STATION_ARRAYS = (
    "latitude_deg",
    "longitude_deg",
    "station_seed",
    "kappa_s",
    "q_frequency_exponent",
)


def segment_arguments() -> dict:
    """Keyword arguments for a valid 3-by-4 segment."""
    return {
        "longitude_deg": 173.0,
        "latitude_deg": -43.0,
        "strike_deg": 220.0,
        "dip_deg": 70.0,
        "rake_deg": 160.0,
        "top_depth_km": 0.0,
        "subfault_length_km": 1.5,
        "subfault_width_km": 1.5,
        "hypocentre_along_strike_km": 0.0,
        "hypocentre_down_dip_km": 1.5,
        "moment_n_m": np.full((3, 4), 3e16, np.float32),
        "rise_time_s": np.full((3, 4), 0.5, np.float32),
        "rupture_time_s": np.zeros((3, 4), np.float32),
        "stress_drop_bars": np.full((3, 4), 50.0, np.float32),
    }


def velocity_arguments() -> dict:
    """Keyword arguments for a valid three-layer model."""
    return {
        "thickness_km": np.array([1.0, 2.0, 0.0], np.float32),
        "vp_km_s": np.array([3.0, 5.0, 6.0]),
        "vsh_km_s": np.array([1.5, 2.8, 3.5]),
        "density_g_cm3": np.array([2.1, 2.5, 2.7]),
        "quality_factor_p": np.array([100.0, 200.0, 400.0], np.float32),
        "quality_factor_s": np.array([50.0, 100.0, 200.0], np.float32),
        "vs_moho_km_s": 999.9,
    }


def station_arguments() -> dict:
    """Keyword arguments for a valid two-station batch."""
    return {
        "latitude_deg": np.array([-43.4, -43.6], np.float32),
        "longitude_deg": np.array([172.6, 172.4], np.float32),
        "station_seed": station_seeds(1234, ["CHCH", "LINC"]),
        "kappa_s": np.array([0.045, 0.045], np.float32),
        "q_frequency_exponent": np.array([0.6, 0.6], np.float32),
    }


def test_valid_input_still_builds_the_extension_types() -> None:
    """The validated constructors return the Rust objects, and isinstance still holds."""
    segment = FaultSegment(**segment_arguments())
    velocity_model = VelocityModel1D(**velocity_arguments())
    assert isinstance(segment, extension.FaultSegment)
    assert isinstance(segment, FaultSegment)
    assert isinstance(velocity_model, extension.VelocityModel1D)
    assert isinstance(velocity_model, VelocityModel1D)
    assert not isinstance(velocity_model, FaultSegment)
    assert SlipModel([segment]).subfault_count == 12


@pytest.mark.parametrize("name", GRIDS)
def test_a_float64_grid_names_the_argument(name: str) -> None:
    arguments = segment_arguments()
    arguments[name] = arguments[name].astype(np.float64)
    message = (
        f"FaultSegment: '{name}' must be a 2-D float32 array, got float64 with shape "
        "(3, 4); use .astype(np.float32)"
    )
    with pytest.raises(TypeError, match=re.escape(message)):
        FaultSegment(**arguments)


@pytest.mark.parametrize("name", GRIDS)
def test_a_1d_grid_names_the_argument(name: str) -> None:
    arguments = segment_arguments()
    arguments[name] = arguments[name].ravel()
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"FaultSegment: '{name}' must be a 2-D float32 array, got float32 with "
            "shape (12,)"
        ),
    ):
        FaultSegment(**arguments)


def test_a_list_grid_names_the_argument() -> None:
    arguments = segment_arguments()
    arguments["moment_n_m"] = [[3e16] * 4] * 3
    with pytest.raises(
        TypeError, match="FaultSegment: 'moment_n_m' must be a 2-D float32"
    ):
        FaultSegment(**arguments)


@pytest.mark.parametrize(
    ("name", "expected", "wrong"),
    [(name, "float32", np.float64) for name in FLOAT32_LAYERS]
    + [(name, "float64", np.float32) for name in FLOAT64_LAYERS],
)
def test_a_wrong_dtype_layer_names_the_argument(
    name: str, expected: str, wrong: type
) -> None:
    arguments = velocity_arguments()
    arguments[name] = arguments[name].astype(wrong)
    message = (
        f"VelocityModel1D: '{name}' must be a 1-D {expected} array, got "
        f"{np.dtype(wrong)} with shape (3,); use .astype(np.{expected})"
    )
    with pytest.raises(TypeError, match=re.escape(message)):
        VelocityModel1D(**arguments)


@pytest.mark.parametrize("name", FLOAT32_LAYERS + FLOAT64_LAYERS)
def test_a_2d_layer_names_the_argument(name: str) -> None:
    arguments = velocity_arguments()
    arguments[name] = arguments[name].reshape(3, 1)
    with pytest.raises(
        ValueError, match=re.escape(f"VelocityModel1D: '{name}' must be a 1-D")
    ):
        VelocityModel1D(**arguments)


def test_the_velocity_model_message_spells_out_the_dtype_split() -> None:
    """A caller who built all six the same way learns which three are which."""
    arguments = velocity_arguments()
    arguments["thickness_km"] = arguments["thickness_km"].astype(np.float64)
    with pytest.raises(TypeError) as error:
        VelocityModel1D(**arguments)
    assert "thickness_km, quality_factor_p and quality_factor_s are float32" in str(
        error.value
    )
    assert "vp_km_s, vsh_km_s and density_g_cm3 are float64" in str(error.value)


@pytest.mark.parametrize("name", STATION_ARRAYS)
def test_2d_station_input_names_the_argument(name: str) -> None:
    simulator = Simulator(
        SlipModel([FaultSegment(**segment_arguments())]),
        VelocityModel1D(**velocity_arguments()),
        HfConfig(record=RecordParameters(duration_s=10.0)),
    )
    arguments = station_arguments()
    arguments[name] = arguments[name].reshape(2, 1)
    with pytest.raises(
        ValueError, match=re.escape(f"'{name}' must be 1-D, got shape (2, 1)")
    ):
        simulator.run_stations(**arguments)


@pytest.mark.parametrize(
    ("value", "type_name"),
    [([[50.0] * 4] * 3, "list"), (((50.0,) * 4,) * 3, "tuple"), (None, "NoneType")],
)
def test_a_non_array_grid_names_its_type_and_the_fix(
    value: object, type_name: str
) -> None:
    """The whole message: the type actually passed, and nothing after the fix."""
    arguments = segment_arguments()
    arguments["moment_n_m"] = value
    message = (
        f"FaultSegment: 'moment_n_m' must be a 2-D float32 array, got {type_name}; "
        "use np.asarray(..., dtype=np.float32)"
    )
    with pytest.raises(TypeError) as error:
        FaultSegment(**arguments)
    assert str(error.value) == message


def test_a_grid_error_has_no_trailing_note() -> None:
    """FaultSegment passes no note, so its dtype and ndim messages end at the fix."""
    arguments = segment_arguments()
    arguments["rise_time_s"] = arguments["rise_time_s"].astype(np.float64)
    with pytest.raises(TypeError) as dtype_error:
        FaultSegment(**arguments)
    assert str(dtype_error.value) == (
        "FaultSegment: 'rise_time_s' must be a 2-D float32 array, got float64 with "
        "shape (3, 4); use .astype(np.float32)"
    )

    arguments = segment_arguments()
    arguments["rise_time_s"] = arguments["rise_time_s"].ravel()
    with pytest.raises(ValueError) as ndim_error:
        FaultSegment(**arguments)
    assert str(ndim_error.value) == (
        "FaultSegment: 'rise_time_s' must be a 2-D float32 array, got float32 with "
        "shape (12,)"
    )


def test_a_non_array_layer_appends_the_dtype_note() -> None:
    arguments = velocity_arguments()
    arguments["vp_km_s"] = [3.0, 5.0, 6.0]
    with pytest.raises(TypeError) as error:
        VelocityModel1D(**arguments)
    assert str(error.value) == (
        "VelocityModel1D: 'vp_km_s' must be a 1-D float64 array, got list; "
        "use np.asarray(..., dtype=np.float64) (thickness_km, quality_factor_p and "
        "quality_factor_s are float32; vp_km_s, vsh_km_s and density_g_cm3 are "
        "float64)"
    )


def test_issubclass_answers_for_the_extension_classes() -> None:
    """The validated fronts stand in for the extension classes under issubclass."""
    assert issubclass(extension.FaultSegment, FaultSegment)
    assert issubclass(extension.VelocityModel1D, VelocityModel1D)
    assert not issubclass(extension.VelocityModel1D, FaultSegment)
    assert not issubclass(extension.FaultSegment, VelocityModel1D)
    assert not issubclass(int, FaultSegment)
    assert not issubclass(np.ndarray, VelocityModel1D)


SCALARS = (
    "longitude_deg",
    "latitude_deg",
    "strike_deg",
    "dip_deg",
    "rake_deg",
    "top_depth_km",
    "subfault_length_km",
    "subfault_width_km",
    "hypocentre_along_strike_km",
    "hypocentre_down_dip_km",
)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("name", SCALARS)
def test_a_non_finite_scalar_names_the_argument(name: str, value: float) -> None:
    """A non-finite origin or orientation would otherwise give a NaN record."""
    arguments = segment_arguments()
    arguments[name] = value
    with pytest.raises(ValueError, match=f"^{name} must be finite"):
        FaultSegment(**arguments)


@pytest.mark.parametrize("value", [90.5, -95.0])
def test_a_fault_latitude_outside_the_globe_is_rejected(value: float) -> None:
    arguments = segment_arguments()
    arguments["latitude_deg"] = value
    with pytest.raises(ValueError, match=r"^latitude_deg must be within \[-90, 90\]"):
        FaultSegment(**arguments)


@pytest.mark.parametrize("value", [90.0, -90.0])
def test_a_polar_fault_latitude_is_accepted(value: float) -> None:
    arguments = segment_arguments()
    arguments["latitude_deg"] = value
    FaultSegment(**arguments)


@pytest.mark.parametrize("value", [0.0, -1.5])
@pytest.mark.parametrize("name", ["subfault_length_km", "subfault_width_km"])
def test_a_non_positive_subfault_size_names_the_argument(
    name: str, value: float
) -> None:
    """Caught here rather than as a misleading zero-moment error in Simulator."""
    arguments = segment_arguments()
    arguments[name] = value
    with pytest.raises(ValueError, match=f"^{name} must be positive"):
        FaultSegment(**arguments)


TAPER_FIELDS = ("fraction", "shallow", "deep", "sigma")
POSITIVE_TAPER_FIELDS = ("fraction", "shallow", "deep")


def build_simulator(source: SourceParameters) -> Simulator:
    """Build a simulator over the valid fixtures with the given source."""
    config = HfConfig(record=RecordParameters(duration_s=40.0, dt=0.01), source=source)
    return Simulator(
        SlipModel([FaultSegment(**segment_arguments())]),
        VelocityModel1D(**velocity_arguments()),
        config,
    )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "name", ["corner_frequency_constant", "corner_frequency_alpha"]
)
def test_a_non_finite_corner_frequency_coefficient_names_the_argument(
    name: str, value: float
) -> None:
    """A NaN coefficient would otherwise give an all-zero record."""
    with pytest.raises(ValueError, match=f"^{name} must be finite"):
        # Ty cannot see that neither of the accessed attributes require a RuptureVelocity
        build_simulator(SourceParameters(**{name: value}))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("value", [0.0, -2.0])
def test_a_non_positive_corner_frequency_constant_is_rejected(value: float) -> None:
    """A zero c0 gives a zero corner frequency and an infinite window."""
    with pytest.raises(ValueError, match="^corner_frequency_constant must be positive"):
        build_simulator(SourceParameters(corner_frequency_constant=value))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", TAPER_FIELDS)
def test_a_non_finite_event_taper_names_the_field(field: str, value: float) -> None:
    source = SourceParameters(rupture_velocity=RuptureVelocity(**{field: value}))
    with pytest.raises(ValueError, match=f"^rupture_velocity_{field} must be finite"):
        build_simulator(source)


@pytest.mark.parametrize("value", [0.0, -0.8])
@pytest.mark.parametrize("field", POSITIVE_TAPER_FIELDS)
def test_a_non_positive_event_taper_names_the_field(field: str, value: float) -> None:
    source = SourceParameters(rupture_velocity=RuptureVelocity(**{field: value}))
    with pytest.raises(ValueError, match=f"^rupture_velocity_{field} must be positive"):
        build_simulator(source)


def test_a_negative_event_taper_sigma_is_rejected() -> None:
    source = SourceParameters(rupture_velocity=RuptureVelocity(sigma=-0.1))
    with pytest.raises(
        ValueError, match="^rupture_velocity_sigma must be non-negative"
    ):
        build_simulator(source)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", TAPER_FIELDS)
def test_a_non_finite_segment_taper_names_the_field(field: str, value: float) -> None:
    arguments = segment_arguments()
    arguments["rupture_velocity"] = RuptureVelocity(**{field: value})
    with pytest.raises(
        ValueError, match=re.escape(f"rupture_velocity.{field} must be finite")
    ):
        FaultSegment(**arguments)


@pytest.mark.parametrize("value", [0.0, -0.8])
@pytest.mark.parametrize("field", POSITIVE_TAPER_FIELDS)
def test_a_non_positive_segment_taper_names_the_field(field: str, value: float) -> None:
    arguments = segment_arguments()
    arguments["rupture_velocity"] = RuptureVelocity(**{field: value})
    with pytest.raises(
        ValueError, match=re.escape(f"rupture_velocity.{field} must be positive")
    ):
        FaultSegment(**arguments)


def test_a_negative_segment_taper_sigma_is_rejected() -> None:
    arguments = segment_arguments()
    arguments["rupture_velocity"] = RuptureVelocity(sigma=-0.1)
    with pytest.raises(
        ValueError, match=re.escape("rupture_velocity.sigma must be non-negative")
    ):
        FaultSegment(**arguments)


def test_a_zero_taper_sigma_is_accepted() -> None:
    """Zero scatter switches the perturbation off; it is a valid choice."""
    arguments = segment_arguments()
    arguments["rupture_velocity"] = RuptureVelocity(sigma=0.0)
    FaultSegment(**arguments)
    build_simulator(SourceParameters(rupture_velocity=RuptureVelocity(sigma=0.0)))


POSITIVE_LAYERS = (
    "vp_km_s",
    "vsh_km_s",
    "density_g_cm3",
    "quality_factor_p",
    "quality_factor_s",
)


def with_first_layer(name: str, value: float) -> dict:
    """Valid velocity-model arguments with the first layer of `name` set to `value`."""
    arguments = velocity_arguments()
    layer = arguments[name].copy()
    layer[0] = value
    arguments[name] = layer
    return arguments


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("name", ("thickness_km",) + POSITIVE_LAYERS)
def test_a_non_finite_layer_value_names_the_argument(name: str, value: float) -> None:
    """A non-finite layer value would otherwise give a NaN or silently changed record."""
    with pytest.raises(ValueError, match=f"^{name} must be finite"):
        VelocityModel1D(**with_first_layer(name, value))


@pytest.mark.parametrize("value", [0.0, -1.5])
@pytest.mark.parametrize("name", POSITIVE_LAYERS)
def test_a_non_positive_layer_value_names_the_argument(name: str, value: float) -> None:
    """A zero or negative velocity, density or Q gives a NaN record or a panic."""
    with pytest.raises(ValueError, match=f"^{name} must be positive"):
        VelocityModel1D(**with_first_layer(name, value))


def test_a_negative_layer_thickness_is_rejected() -> None:
    with pytest.raises(ValueError, match="^thickness_km must be non-negative"):
        VelocityModel1D(**with_first_layer("thickness_km", -1.0))


def test_a_zero_layer_thickness_is_accepted() -> None:
    """The half-space row is conventionally given zero thickness."""
    arguments = velocity_arguments()
    arguments["thickness_km"] = np.array([1.0, 0.0, 0.0], np.float32)
    VelocityModel1D(**arguments)


def test_a_nan_moho_velocity_is_rejected() -> None:
    """A NaN would silently switch Moho truncation off."""
    arguments = velocity_arguments()
    arguments["vs_moho_km_s"] = float("nan")
    with pytest.raises(ValueError, match="^vs_moho_km_s must not be NaN"):
        VelocityModel1D(**arguments)
