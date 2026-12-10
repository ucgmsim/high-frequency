"""Stochastic high-frequency seismogram generation.

A Rust port of EMOD3D's ``hb_high_v6.0.3`` (``BINMOD``/``VERSION1``), statistically
equivalent to the production Fortran at ±2% on intensity-measure means.

The interface is batched. Each station carries its own ``uint64`` seed, so stations are
independent and a batch can be reordered, sliced or resumed without changing any
waveform.

Nothing in the package is tied to a region: distance and azimuth are WGS84 geodesics,
and the caller supplies the velocity model, kappa and the Q exponent. Some defaults are
the values of New Zealand production runs, not published ones; the "Regional
calibration" section of the README lists them and the inputs to set for a new region.

Examples
--------
The source and station below are in Canterbury, New Zealand. The location is only an
example, not a limit of the package: any latitude and longitude works.

>>> import numpy as np
>>> from hf_simulation import FaultSegment, HfConfig, SlipModel, VelocityModel1D
>>> from hf_simulation import RecordParameters, Simulator, station_seeds
>>> segment = FaultSegment(
...     longitude_deg=173.0, latitude_deg=-43.0,
...     strike_deg=220.0, dip_deg=70.0, rake_deg=160.0,
...     top_depth_km=0.0, subfault_length_km=1.5, subfault_width_km=1.5,
...     hypocentre_along_strike_km=0.0, hypocentre_down_dip_km=1.5,
...     slip=np.full((3, 4), 50.0, np.float32),
...     rise_time_s=np.full((3, 4), 0.5, np.float32),
...     rupture_time_s=np.zeros((3, 4), np.float32),
...     stress_drop_bars=np.full((3, 4), 50.0, np.float32),
... )
>>> simulator = Simulator(
...     SlipModel([segment]),
...     VelocityModel1D(
...         thickness_km=np.array([1.0, 2.0, 0.0], np.float32),
...         vp_km_s=np.array([3.0, 5.0, 6.0]),
...         vsh_km_s=np.array([1.5, 2.8, 3.5]),
...         density_g_cm3=np.array([2.1, 2.5, 2.7]),
...         quality_factor_p=np.array([100.0, 200.0, 400.0], np.float32),
...         quality_factor_s=np.array([50.0, 100.0, 200.0], np.float32),
...         vs_moho_km_s=999.9,
...     ),
...     HfConfig(record=RecordParameters(duration_s=40.0)),
... )
>>> waveform = simulator.run_stations(
...     latitude_deg=np.array([-43.4], np.float32),
...     longitude_deg=np.array([172.6], np.float32),
...     station_seed=station_seeds(1234, ["CHCH"]),
...     kappa_s=np.array([0.045], np.float32),
...     q_frequency_exponent=np.array([0.6], np.float32),
... )
>>> waveform.shape[0]
3
>>> bool(np.abs(waveform).max() > 0)
True
"""

import dataclasses
import enum
import hashlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from numpy.random import SeedSequence

from hf_simulation._hf_simulation import (
    FaultSegment as _RustFaultSegment,
)
from hf_simulation._hf_simulation import (
    HfConfig as _RustHfConfig,
)
from hf_simulation._hf_simulation import (
    PathParameters as _RustPathParameters,
)
from hf_simulation._hf_simulation import (
    RecordParameters as _RustRecordParameters,
)
from hf_simulation._hf_simulation import (
    Simulator as _RustSimulator,
)
from hf_simulation._hf_simulation import (
    SiteParameters as _RustSiteParameters,
)
from hf_simulation._hf_simulation import (
    SlipModel,
)
from hf_simulation._hf_simulation import (
    SourceParameters as _RustSourceParameters,
)
from hf_simulation._hf_simulation import (
    VelocityModel1D as _RustVelocityModel1D,
)

__all__ = [
    "COMPONENTS",
    "FaultSegment",
    "HfConfig",
    "PathDurationModel",
    "PathParameters",
    "Ray",
    "RecordParameters",
    "RuptureVelocity",
    "Simulator",
    "SiteParameters",
    "SlipModel",
    "SourceParameters",
    "VelocityModel1D",
    "station_seeds",
]


class Ray(enum.IntEnum):
    """A ray path to sum over.

    Only the paths that are meaningful are listed: the Rust tracer decodes any non-negative
    integer by parity, but a value outside this set names a Moho multiple nothing has ever
    run. A negative value, or an empty rayset, is rejected when the simulator is built.
    """

    STRAIGHT = 0
    """No ray tracing: a straight-line geometric path."""
    DIRECT = 1
    """The direct upgoing ray. What production uses."""
    MOHO_REFLECTION = 2
    """Down to the Moho and back up."""


class PathDurationModel(enum.IntEnum):
    """How record duration grows with distance.

    The integer values are non-contiguous; only these codes name a duration model.
    """

    GRAVES_PITARKA_2010 = 0
    """Graves and Pitarka (2010) eq. 17, slope 0.063 s/km."""
    WESTERN_US = 1
    """Slope 0.070 s/km."""
    EASTERN_NORTH_AMERICA = 2
    """Slope 0.100 s/km."""
    BOORE_THOMPSON_2014 = 11
    """Boore and Thompson (2014) Table 1, active crustal regions."""
    BOORE_THOMPSON_2015 = 12
    """Boore and Thompson (2015), stable continental regions."""


# Component order of the returned array's first axis. It matches the production Fortran's
# output files and the order `hf_sim.py` labels its xarray dimension with.
COMPONENTS = ("090", "000", "ver")


def _check_array(
    owner: str,
    name: str,
    value: object,
    dtype: type[np.generic],
    ndim: int,
    note: str = "",
) -> None:
    """Reject an array the extension would refuse, naming the argument.

    pyo3-numpy only accepts an exact dtype and number of dimensions, and otherwise raises
    ``TypeError: 'ndarray' object is not an instance of 'ndarray'``, which names neither.
    Nothing is converted here: the caller is told what to pass instead.

    Parameters
    ----------
    owner : str
        The class or method being called, for the message.
    name : str
        The argument's name.
    value : object
        What was passed.
    dtype : type[np.generic]
        The dtype the extension requires.
    ndim : int
        The number of dimensions the extension requires.
    note : str, optional
        Extra context appended to the message.

    Raises
    ------
    TypeError
        If ``value`` is not a numpy array, or has the wrong dtype.
    ValueError
        If ``value`` has the wrong number of dimensions.
    """
    expected = np.dtype(dtype)
    if isinstance(value, np.ndarray):
        got = f"{value.dtype} with shape {value.shape}"
    else:
        got = type(value).__name__
    message = f"{owner}: {name!r} must be a {ndim}-D {expected} array, got {got}"
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{message}; use np.asarray(..., dtype=np.{expected}){note}")
    if value.dtype != expected:
        raise TypeError(f"{message}; use .astype(np.{expected}){note}")
    if value.ndim != ndim:
        raise ValueError(f"{message}{note}")


class _ValidatedConstructor(type):
    """Metaclass making a validating front for an extension class behave as that class.

    pyo3 classes cannot be subclassed, so the front's ``__new__`` checks its arguments and
    returns the extension object itself; these hooks keep ``isinstance`` and
    ``issubclass`` answering for the extension class.
    """

    _extension: type

    def __instancecheck__(cls, instance: object) -> bool:
        """Whether ``instance`` is an object of the wrapped extension class."""
        return isinstance(instance, cls._extension)

    def __subclasscheck__(cls, subclass: type) -> bool:
        """Whether ``subclass`` is the wrapped extension class (or a subclass)."""
        return issubclass(subclass, cls._extension)


_FAULT_SEGMENT_GRIDS = ("slip", "rise_time_s", "rupture_time_s", "stress_drop_bars")
_VELOCITY_MODEL_DTYPES: dict[str, type[np.generic]] = {
    "thickness_km": np.float32,
    "vp_km_s": np.float64,
    "vsh_km_s": np.float64,
    "density_g_cm3": np.float64,
    "quality_factor_p": np.float32,
    "quality_factor_s": np.float32,
}

if TYPE_CHECKING:
    # The stub describes the real call, and what is constructed is the extension object.
    FaultSegment = _RustFaultSegment
    VelocityModel1D = _RustVelocityModel1D
else:

    class FaultSegment(metaclass=_ValidatedConstructor):
        """One fault segment: geometry plus the four subfault grids.

        Takes the same keyword arguments as the extension class and returns an object of
        it. The four grids ``slip``, ``rise_time_s``, ``rupture_time_s`` and
        ``stress_drop_bars`` must be 2-D ``float32`` arrays; anything else is rejected
        with a message naming the argument rather than pyo3's anonymous ``TypeError``.
        An optional ``rupture_velocity`` (a :class:`RuptureVelocity`) replaces the event's
        ``SourceParameters.rupture_velocity`` for this segment's subfaults.
        """

        _extension = _RustFaultSegment

        def __new__(cls, **arguments: Any) -> _RustFaultSegment:
            """Check the grids, then build the extension segment.

            Parameters
            ----------
            **arguments : Any
                The extension class's keyword arguments.

            Returns
            -------
            _RustFaultSegment
                The segment.
            """
            for name in _FAULT_SEGMENT_GRIDS:
                if name in arguments:
                    _check_array("FaultSegment", name, arguments[name], np.float32, 2)
            return _RustFaultSegment(**arguments)

    class VelocityModel1D(metaclass=_ValidatedConstructor):
        """The 1-D velocity model, truncated at the Moho on construction.

        Takes the same keyword arguments as the extension class and returns an object of
        it. Every array is 1-D, but the dtypes are split: ``thickness_km``,
        ``quality_factor_p`` and ``quality_factor_s`` are ``float32``; ``vp_km_s``,
        ``vsh_km_s`` and ``density_g_cm3`` are ``float64``. Anything else is rejected
        with a message naming the argument.
        """

        _extension = _RustVelocityModel1D

        def __new__(cls, **arguments: Any) -> _RustVelocityModel1D:
            """Check the layer arrays, then build the extension model.

            Parameters
            ----------
            **arguments : Any
                The extension class's keyword arguments.

            Returns
            -------
            _RustVelocityModel1D
                The model.
            """
            note = (
                " (thickness_km, quality_factor_p and quality_factor_s are float32; "
                "vp_km_s, vsh_km_s and density_g_cm3 are float64)"
            )
            for name, dtype in _VELOCITY_MODEL_DTYPES.items():
                if name in arguments:
                    _check_array(
                        "VelocityModel1D", name, arguments[name], dtype, 1, note
                    )
            return _RustVelocityModel1D(**arguments)


# Bytes of BLAKE2b digest used for a station-name hash. Eight gives a 64-bit value with no
# collisions across the largest station lists in use (5000 names measured clean).
_NAME_HASH_BYTES = 8


def _name_hash(name: str) -> int:
    """Hash a station name to an unsigned 64-bit integer, stably across processes.

    Parameters
    ----------
    name : str
        The station name.

    Returns
    -------
    int
        An unsigned 64-bit hash. Unsigned matters: ``SeedSequence`` rejects negative
        entropy outright, and ``workflow.utils.stable_hash`` returns a *signed* int.
    """
    # Same algorithm as workflow.utils.stable_hash, reimplemented rather than imported
    # because `workflow` is this package's consumer -- depending on it would be circular.
    # `signed=False` is the difference that matters; see the docstring.
    return int.from_bytes(
        hashlib.blake2b(name.encode("utf-8"), digest_size=_NAME_HASH_BYTES).digest(),
        "little",
        signed=False,
    )


def station_seeds(
    root_seed: int, station_names: Sequence[str]
) -> npt.NDArray[np.uint64]:
    """Derive per-station seeds that depend on the name, not the position.

    Each name is hashed and mixed with ``root_seed`` through
    :class:`numpy.random.SeedSequence`, so the result is invariant to the order and the
    number of stations passed. Adding a station to a run leaves every other station's
    waveform untouched, and ``station_seeds(root, names[a:b])`` equals
    ``station_seeds(root, names)[a:b]``.

    Parameters
    ----------
    root_seed : int
        The run's root seed. Must be non-negative.
    station_names : Sequence of str
        Station names. Order is irrelevant to the result.

    Returns
    -------
    npt.NDArray[np.uint64]
        One seed per station, in the order the names were given.

    Raises
    ------
    ValueError
        If ``root_seed`` is negative, which ``SeedSequence`` cannot accept as entropy.

    Notes
    -----
    If you are running several realisations of the same station, use ``SeedSequence(root_seed).spawn(n)`` instead.
    """
    if root_seed < 0:
        raise ValueError(
            f"root_seed must be non-negative, got {root_seed}; SeedSequence rejects "
            "negative entropy"
        )
    return np.array(
        [
            SeedSequence(entropy=[root_seed, _name_hash(name)]).generate_state(
                1, dtype=np.uint64
            )[0]
            for name in station_names
        ],
        dtype=np.uint64,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class RuptureVelocity:
    """The depth-dependent rupture-velocity taper.

    Rupture propagates more slowly near the surface. Graves and Pitarka (2010) model that
    as a "shallow weak zone" above 5 km; the 2015 paper added an analogous deep one. The
    transition depths are not settable -- they track the deepest hypocentre -- but these
    three multipliers are.

    :class:`SourceParameters` holds the event's taper. A :class:`FaultSegment` given its
    own ``rupture_velocity`` uses that one instead, so a joint rupture of sources with
    different tapers keeps each one's.
    """

    fraction: float = 0.8
    """Rupture velocity as a fraction of the local shear-wave velocity.

    Graves and Pitarka (2010) set the average rupture speed at 80% of it.
    """
    shallow: float = 0.6
    """Multiplier at the shallow end of the taper.

    **Not the published value.** Graves and Pitarka (2010) give 70% for the shallow weak
    zone; 0.6 is the locally calibrated value used in production. Set it explicitly for
    another region.
    """
    deep: float = 0.6
    """Multiplier at the deep end of the taper.

    **Not the published value** either: Graves and Pitarka (2015) give a 30% reduction,
    a multiplier of 0.7. 0.6 is the production value. Set it explicitly for another region.
    """
    sigma: float = 0.1
    """Log-normal scatter on the factor. Live in production, unlike the two multipliers."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class SourceParameters:
    """The earthquake source: corner frequency and how fast the rupture travels.

    The radiation strength, the stress parameter, is per subfault and lives on
    :class:`FaultSegment` as ``stress_drop_bars``.
    """

    corner_frequency_constant: float = 2.0
    """The c0 coefficient of Graves and Pitarka (2010) eq. 13 / (2015) eq. 1.

    2.0 is the 2015 value; the 2010 paper used 2.1. The code follows the 2015
    parameterisation throughout.
    """
    corner_frequency_alpha: float = 0.1
    """The c_alpha coefficient of the dip-and-rake corner-frequency adjustment."""
    rupture_velocity: RuptureVelocity = dataclasses.field(
        default_factory=RuptureVelocity
    )
    """The depth-dependent rupture-velocity taper."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class PathParameters:
    """The path from source to site shared by every station.

    The Q frequency exponent varies by station, so it is an argument of
    :meth:`Simulator.run_stations` instead.
    """

    rayset: tuple[Ray, ...] = (Ray.DIRECT,)
    """Ray paths to sum over."""
    path_duration_model: PathDurationModel = PathDurationModel.GRAVES_PITARKA_2010
    """How record duration grows with distance.

    The default is the published Graves and Pitarka (2010) model. Production does not use
    the default: it runs ``BOORE_THOMPSON_2014``, for active crustal regions. Choose the
    model for the region's tectonic setting.
    """


@dataclasses.dataclass(frozen=True, kw_only=True)
class SiteParameters:
    """The near-surface parameters shared by every station.

    Quarter-wavelength site amplification is always applied and is not a field here.
    Kappa varies by station, so it is an argument of :meth:`Simulator.run_stations`
    instead.
    """

    fmax_hz: float = 10.0
    """High-frequency cutoff."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class RecordParameters:
    """The shape of the record to produce."""

    duration_s: float
    """Record length, seconds. No default: it is a property of the run, not of the physics."""
    dt: float = 0.005
    """Sample interval, seconds."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class HfConfig:
    """Physical configuration for a high-frequency run.

    The four groups mirror the simulation core's own decomposition exactly, field for
    field, so that a configuration written down elsewhere -- a workflow realisation, say --
    can be deserialised straight into this rather than translated into it.

    **These defaults are the single source of truth.** The core takes concrete values for
    all of them and has no defaults of its own, so what is written here is what runs.
    """

    record: RecordParameters
    """Duration and sample interval. Required, because `duration_s` has no default."""
    source: SourceParameters = dataclasses.field(default_factory=SourceParameters)
    path: PathParameters = dataclasses.field(default_factory=PathParameters)
    site: SiteParameters = dataclasses.field(default_factory=SiteParameters)

    def _to_rust(self) -> _RustHfConfig:
        """Build the Rust configuration objects this dataclass describes.

        Returns
        -------
        _RustHfConfig
            The same values, as the types the simulation core takes.
        """
        return _RustHfConfig(
            source=_RustSourceParameters(
                corner_frequency_constant=self.source.corner_frequency_constant,
                corner_frequency_alpha=self.source.corner_frequency_alpha,
                rupture_velocity_fraction=self.source.rupture_velocity.fraction,
                rupture_velocity_shallow=self.source.rupture_velocity.shallow,
                rupture_velocity_deep=self.source.rupture_velocity.deep,
                rupture_velocity_sigma=self.source.rupture_velocity.sigma,
            ),
            path=_RustPathParameters(
                rayset=[int(ray) for ray in self.path.rayset],
                path_duration_model=int(self.path.path_duration_model),
            ),
            site=_RustSiteParameters(fmax_hz=self.site.fmax_hz),
            record=_RustRecordParameters(
                duration_s=self.record.duration_s, dt=self.record.dt
            ),
        )


class Simulator:
    """A configured simulation, ready to run stations against.

    Build one per source. Everything that does not depend on where the receiver is — the
    air layer, the slip-model normalisation, the moment scaling — is done once here rather
    than once per station.

    Notes
    -----
    :meth:`run_stations` releases the GIL and does not mutate the simulator, so one of
    these can be shared across a **dask thread pool**. It is deliberately not picklable:
    ``dask.distributed`` would have to send it between processes, and re-deriving the
    normalisation on the far side is a failure mode better refused than hidden. There is
    also no internal thread pool by design — with dask on top, two schedulers competing
    for the same cores oversubscribe them.
    """

    def __init__(
        self,
        slip_model: SlipModel,
        velocity_model: VelocityModel1D,
        config: HfConfig,
    ) -> None:
        """Prepare a simulation.

        Parameters
        ----------
        slip_model : SlipModel
            The fault, as one or more :class:`FaultSegment`.
        velocity_model : VelocityModel1D
            The 1-D velocity structure.
        config : HfConfig
            Physical configuration.

        Raises
        ------
        ValueError
            If the slip model's segments disagree on subfault size, or no subfault
            carries enough relative moment to radiate (for example, all-zero slip).
        """
        self._inner = _RustSimulator(config._to_rust(), slip_model, velocity_model)

    def run_stations(
        self,
        *,
        latitude_deg: npt.NDArray[np.float32],
        longitude_deg: npt.NDArray[np.float32],
        station_seed: npt.NDArray[np.uint64],
        kappa_s: npt.NDArray[np.float32],
        q_frequency_exponent: npt.NDArray[np.float32],
    ) -> npt.NDArray[np.float32]:
        """Simulate a batch of stations.

        Parameters
        ----------
        latitude_deg : npt.NDArray[np.float32]
            Station latitudes, one per station.
        longitude_deg : npt.NDArray[np.float32]
            Station longitudes, one per station.
        station_seed : npt.NDArray[np.uint64]
            Per-station seeds, one per station. See :func:`station_seeds`.
        kappa_s : npt.NDArray[np.float32]
            Near-surface attenuation, seconds, one per station. Anderson and Hough
            (1984). Production uses 0.045, a New Zealand value; use a regional or
            site-specific one elsewhere.
        q_frequency_exponent : npt.NDArray[np.float32]
            The x in Q(f) = Q0 * f^x, one per station. Production uses 0.6, a New
            Zealand value; use a regional one elsewhere.

        Returns
        -------
        npt.NDArray[np.float32]
            Acceleration in cm/s^2, shaped ``(3, n_station, n_time)`` with the first axis
            ordered as :data:`COMPONENTS`.

        Raises
        ------
        ValueError
            If the arrays do not have one entry per station, the batch is empty, a
            latitude, longitude, kappa or Q exponent is not finite, or a latitude is
            outside [-90, 90]. The message names the first offending station index.
        TypeError
            If ``station_seed`` is not an integer array. A float seed would be truncated
            or rounded to a different seed rather than refused.
        """
        latitude = np.ascontiguousarray(latitude_deg, dtype=np.float32)
        longitude = np.ascontiguousarray(longitude_deg, dtype=np.float32)
        seed_array = np.asarray(station_seed)
        if not np.issubdtype(seed_array.dtype, np.integer):
            raise TypeError(
                "run_stations: 'station_seed' must be an integer array (see "
                f"station_seeds), got {seed_array.dtype}"
            )
        seeds = np.ascontiguousarray(seed_array, dtype=np.uint64)
        kappa = np.ascontiguousarray(kappa_s, dtype=np.float32)
        q_exponent = np.ascontiguousarray(q_frequency_exponent, dtype=np.float32)

        for name, values in (
            ("latitude_deg", latitude),
            ("longitude_deg", longitude),
            ("station_seed", seeds),
            ("kappa_s", kappa),
            ("q_frequency_exponent", q_exponent),
        ):
            if values.ndim != 1:
                raise ValueError(
                    f"run_stations: {name!r} must be 1-D, got shape {values.shape}"
                )
        lengths = {
            "latitude_deg": latitude.shape,
            "longitude_deg": longitude.shape,
            "station_seed": seeds.shape,
            "kappa_s": kappa.shape,
            "q_frequency_exponent": q_exponent.shape,
        }
        if len(set(lengths.values())) != 1:
            raise ValueError(
                "latitude_deg, longitude_deg, station_seed, kappa_s and "
                "q_frequency_exponent must have one entry per station; got shapes "
                f"{lengths}"
            )
        if latitude.size == 0:
            raise ValueError("no stations given, so there is nothing to simulate")
        for name, values in (
            ("latitude_deg", latitude),
            ("longitude_deg", longitude),
            ("kappa_s", kappa),
            ("q_frequency_exponent", q_exponent),
        ):
            bad = np.flatnonzero(~np.isfinite(values))
            if bad.size:
                raise ValueError(
                    f"{name} is not finite at station index {int(bad[0])}: "
                    f"{values.flat[bad[0]]}"
                )
        bad = np.flatnonzero(np.abs(latitude) > 90.0)
        if bad.size:
            raise ValueError(
                f"latitude_deg is outside [-90, 90] at station index {int(bad[0])}: "
                f"{latitude.flat[bad[0]]}"
            )

        return self._inner.run_stations(
            latitude_deg=latitude,
            longitude_deg=longitude,
            station_seed=seeds,
            kappa_s=kappa,
            q_frequency_exponent=q_exponent,
        )
