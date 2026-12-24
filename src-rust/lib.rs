//! Python bindings for the `hb_high` stochastic high-frequency generator.

use hb_high::config::{
    HfConfig, PathDurationModel, PathParameters, RayType, RecordParameters, RuptureVelocity,
    SiteParameters, SourceParameters,
};
use hb_high::input::{Moment, Segment, Station, StochModel, Subfault, build_velocity_model};
use hb_high::sim::Simulator;
use hb_high::state::{InputLayer, VelocityModelInput};
use numpy::ndarray::{Array3, s};
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Components per station: 090, 000, vertical.
const COMPONENT_COUNT: usize = 3;

/// One fault segment: geometry plus the four subfault grids.
///
/// Grids are `(down_dip, along_strike)` for `moment_n_m`/`rise`/`trup`/`stress_drop_bars` and the
/// row order the `.stoch` format itself uses. `rise` is stored but not read by the
/// simulation. `rupture_velocity`, when given, replaces the event's taper for this segment.
#[pyclass(frozen, name = "FaultSegment")]
pub struct PyFaultSegment {
    inner: Segment,
}

/// An `hf_simulation.RuptureVelocity`, read by attribute so the dataclass crosses as it is.
#[derive(FromPyObject)]
struct PyRuptureVelocity {
    #[pyo3(attribute)]
    fraction: f32,
    #[pyo3(attribute)]
    shallow: f32,
    #[pyo3(attribute)]
    deep: f32,
    #[pyo3(attribute)]
    sigma: f32,
}

/// Reject a rupture-velocity taper that would put a NaN or a zero into the corner
/// frequency, naming each field as `{prefix}{field}`.
///
/// `fraction`, `shallow` and `deep` multiply the eq. 13 corner frequency, so a zero gives an
/// infinite eq. 17 window and a NaN an all-zero record. A NaN `sigma` would silently switch
/// the perturbation off.
fn check_taper(prefix: &str, taper: &RuptureVelocity) -> PyResult<()> {
    for (field, value) in [
        ("fraction", taper.frac),
        ("shallow", taper.shallow),
        ("deep", taper.deep),
        ("sigma", taper.rv_sig1),
    ] {
        if !value.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{prefix}{field} must be finite; got {value}"
            )));
        }
    }
    for (field, value) in [
        ("fraction", taper.frac),
        ("shallow", taper.shallow),
        ("deep", taper.deep),
    ] {
        if value <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "{prefix}{field} must be positive; got {value}"
            )));
        }
    }
    if taper.rv_sig1 < 0.0 {
        return Err(PyValueError::new_err(format!(
            "{prefix}sigma must be non-negative; got {}",
            taper.rv_sig1
        )));
    }
    Ok(())
}

#[pymethods]
impl PyFaultSegment {
    #[new]
    #[pyo3(signature = (*, longitude_deg, latitude_deg, strike_deg, dip_deg, rake_deg,
                        top_depth_km, subfault_length_km, subfault_width_km,
                        hypocentre_along_strike_km, hypocentre_down_dip_km,
                        moment_n_m, rise_time_s, rupture_time_s, stress_drop_bars,
                        rupture_velocity=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        longitude_deg: f32,
        latitude_deg: f32,
        strike_deg: f32,
        dip_deg: f32,
        rake_deg: f32,
        top_depth_km: f32,
        subfault_length_km: f32,
        subfault_width_km: f32,
        hypocentre_along_strike_km: f32,
        hypocentre_down_dip_km: f32,
        moment_n_m: PyReadonlyArray2<f32>,
        rise_time_s: PyReadonlyArray2<f32>,
        rupture_time_s: PyReadonlyArray2<f32>,
        stress_drop_bars: PyReadonlyArray2<f32>,
        rupture_velocity: Option<PyRuptureVelocity>,
    ) -> PyResult<Self> {
        // A non-finite origin or orientation reaches the geodesic and radiation-pattern
        // terms and comes back as a NaN record rather than an error.
        for (name, value) in [
            ("longitude_deg", longitude_deg),
            ("latitude_deg", latitude_deg),
            ("strike_deg", strike_deg),
            ("dip_deg", dip_deg),
            ("rake_deg", rake_deg),
            ("top_depth_km", top_depth_km),
            ("subfault_length_km", subfault_length_km),
            ("subfault_width_km", subfault_width_km),
            ("hypocentre_along_strike_km", hypocentre_along_strike_km),
            ("hypocentre_down_dip_km", hypocentre_down_dip_km),
        ] {
            if !value.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "{name} must be finite; got {value}"
                )));
            }
        }
        if latitude_deg.abs() > 90.0 {
            return Err(PyValueError::new_err(format!(
                "latitude_deg must be within [-90, 90]; got {latitude_deg}"
            )));
        }
        // A zero or negative subfault area would otherwise surface later as a misleading
        // "no subfault carries moment" error from the simulator.
        for (name, value) in [
            ("subfault_length_km", subfault_length_km),
            ("subfault_width_km", subfault_width_km),
        ] {
            if value <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "{name} must be positive; got {value}"
                )));
            }
        }
        let rupture_velocity = rupture_velocity.map(|taper| RuptureVelocity {
            frac: taper.fraction,
            shallow: taper.shallow,
            deep: taper.deep,
            rv_sig1: taper.sigma,
        });
        if let Some(taper) = &rupture_velocity {
            check_taper("rupture_velocity.", taper)?;
        }
        let (moment, rise, rupture, stress) = (
            moment_n_m.as_array(),
            rise_time_s.as_array(),
            rupture_time_s.as_array(),
            stress_drop_bars.as_array(),
        );
        // Keyword-only above, so the twelve scalars cannot be transposed positionally. The
        // grids still can be, which is what this checks.
        if moment.dim() != rise.dim()
            || moment.dim() != rupture.dim()
            || moment.dim() != stress.dim()
        {
            return Err(PyValueError::new_err(format!(
                "moment_n_m {:?}, rise_time_s {:?}, rupture_time_s {:?} and stress_drop_bars {:?} \
                 must have the same shape -- they describe the same subfaults",
                moment.dim(),
                rise.dim(),
                rupture.dim(),
                stress.dim()
            )));
        }
        // The stress parameter divides the finite-fault factor `F_i`, so a zero, negative or
        // non-finite value would put an infinity or a NaN into every sample downstream.
        if let Some(bad) = stress
            .iter()
            .find(|value| !(value.is_finite() && **value > 0.0))
        {
            return Err(PyValueError::new_err(format!(
                "stress_drop_bars must be positive and finite everywhere; got {bad}"
            )));
        }
        // The moments sum to the total, so one NaN or infinity poisons every subfault's
        // strength; a negative one silently changes the record.
        if let Some(bad) = moment
            .iter()
            .find(|value| !(value.is_finite() && **value >= 0.0))
        {
            return Err(PyValueError::new_err(format!(
                "moment_n_m must be non-negative and finite everywhere; got {bad}"
            )));
        }
        // Rupture time is truncated to a sample index, which saturates a NaN to zero and
        // would silently move the subfault to origin time.
        if let Some(bad) = rupture.iter().find(|value| !value.is_finite()) {
            return Err(PyValueError::new_err(format!(
                "rupture_time_s must be finite everywhere; got {bad}"
            )));
        }
        let (down_dip_count, along_strike_count) = moment.dim();
        if down_dip_count == 0 || along_strike_count == 0 {
            return Err(PyValueError::new_err(
                "a segment needs at least one subfault; got an empty grid",
            ));
        }

        // Strike index fastest, one row per down-dip index -- the order every accumulation
        // over the grid runs in, so it is built that way rather than transposed later.
        let subfaults = (0..down_dip_count)
            .flat_map(|j| {
                (0..along_strike_count).map(move |i| Subfault {
                    moment: Moment(moment[[j, i]]),
                    rise_time_s: rise[[j, i]],
                    rupture_time_s: rupture[[j, i]],
                    stress_drop_bars: stress[[j, i]],
                })
            })
            .collect();

        Ok(Self {
            inner: Segment::builder()
                .fault_lon_deg(longitude_deg)
                .fault_lat_deg(latitude_deg)
                .along_strike_count(along_strike_count)
                .down_dip_count(down_dip_count)
                .subfault_length_km(subfault_length_km)
                .subfault_width_km(subfault_width_km)
                .strike_deg(strike_deg)
                .dip_deg(dip_deg)
                .rake_deg(rake_deg)
                .top_depth_km(top_depth_km)
                .hypocentre_along_strike_km(hypocentre_along_strike_km)
                .hypocentre_down_dip_km(hypocentre_down_dip_km)
                .maybe_rupture_velocity(rupture_velocity)
                .subfaults(subfaults)
                .build(),
        })
    }
}

/// A whole slip model: one or more [`PyFaultSegment`].
#[pyclass(frozen, name = "SlipModel")]
pub struct PySlipModel {
    inner: StochModel,
}

#[pymethods]
impl PySlipModel {
    #[new]
    fn new(segments: Vec<PyRef<'_, PyFaultSegment>>) -> PyResult<Self> {
        if segments.is_empty() {
            return Err(PyValueError::new_err(
                "a slip model needs at least one segment",
            ));
        }
        let segments = segments.iter().map(|s| s.inner.clone()).collect();
        Ok(Self {
            inner: StochModel::new(segments),
        })
    }

    /// Total subfaults across all segments
    #[getter]
    fn subfault_count(&self) -> usize {
        self.inner.subfault_count
    }
}

/// The 1-D velocity model, already truncated at the Moho.
#[pyclass(frozen, name = "VelocityModel1D")]
pub struct PyVelocityModel {
    input: VelocityModelInput,
}

#[pymethods]
impl PyVelocityModel {
    #[new]
    #[pyo3(signature = (*, thickness_km, vp_km_s, vsh_km_s, density_g_cm3,
                        quality_factor_p, quality_factor_s, vs_moho_km_s))]
    fn new(
        thickness_km: PyReadonlyArray1<f32>,
        vp_km_s: PyReadonlyArray1<f64>,
        vsh_km_s: PyReadonlyArray1<f64>,
        density_g_cm3: PyReadonlyArray1<f64>,
        quality_factor_p: PyReadonlyArray1<f32>,
        quality_factor_s: PyReadonlyArray1<f32>,
        vs_moho_km_s: f64,
    ) -> PyResult<Self> {
        let (thickness, vp, vsh) = (
            thickness_km.as_slice()?,
            vp_km_s.as_slice()?,
            vsh_km_s.as_slice()?,
        );
        let (density, qp, qs) = (
            density_g_cm3.as_slice()?,
            quality_factor_p.as_slice()?,
            quality_factor_s.as_slice()?,
        );
        let lengths = [
            thickness.len(),
            vp.len(),
            vsh.len(),
            density.len(),
            qp.len(),
            qs.len(),
        ];
        if lengths.iter().any(|&n| n != lengths[0]) {
            return Err(PyValueError::new_err(format!(
                "every layer property must have one entry per layer. Got lengths {lengths:?} \
                 for (thickness_km, vp_km_s, vsh_km_s, density_g_cm3, quality_factor_p, \
                 quality_factor_s)"
            )));
        }
        // Nothing downstream checks the layer values: a NaN, zero or negative one comes
        // back as a NaN or silently changed record, or a panic. Zero thickness stays
        // allowed, since the half-space row is conventionally given as 0.
        let widen = |values: &[f32]| values.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
        for (name, values, positive) in [
            ("thickness_km", widen(thickness), false),
            ("vp_km_s", vp.to_vec(), true),
            ("vsh_km_s", vsh.to_vec(), true),
            ("density_g_cm3", density.to_vec(), true),
            ("quality_factor_p", widen(qp), true),
            ("quality_factor_s", widen(qs), true),
        ] {
            if let Some(bad) = values.iter().find(|value| !value.is_finite()) {
                return Err(PyValueError::new_err(format!(
                    "{name} must be finite everywhere; got {bad}"
                )));
            }
            if positive {
                if let Some(bad) = values.iter().find(|value| **value <= 0.0) {
                    return Err(PyValueError::new_err(format!(
                        "{name} must be positive everywhere; got {bad}"
                    )));
                }
            } else if let Some(bad) = values.iter().find(|value| **value < 0.0) {
                return Err(PyValueError::new_err(format!(
                    "{name} must be non-negative everywhere; got {bad}"
                )));
            }
        }
        // `vsh >= NaN` is never true, so a NaN would silently switch Moho truncation off.
        if vs_moho_km_s.is_nan() {
            return Err(PyValueError::new_err("vs_moho_km_s must not be NaN"));
        }

        let layers: Vec<InputLayer> = (0..lengths[0])
            .map(|i| InputLayer {
                // Derived by build_velocity_model, which accumulates it down the column.
                depth_km: 0.0,
                thickness_km: thickness[i],
                vp_km_s: vp[i],
                vsh_km_s: vsh[i],
                density_g_cm3: density[i],
                attenuation_p: qp[i],
                attenuation_s: qs[i],
            })
            .collect();

        let input = build_velocity_model(&layers, vs_moho_km_s)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { input })
    }

    /// Layers remaining after Moho truncation.
    #[getter]
    fn layer_count(&self) -> usize {
        self.input.len()
    }
}

/// The earthquake source: how strong the high-frequency radiation is, and how fast the
/// rupture travels.
#[pyclass(frozen, name = "SourceParameters")]
pub struct PySourceParameters {
    inner: SourceParameters,
}

#[pymethods]
impl PySourceParameters {
    #[new]
    #[pyo3(signature = (*, corner_frequency_constant, corner_frequency_alpha,
                        rupture_velocity_fraction, rupture_velocity_shallow,
                        rupture_velocity_deep, rupture_velocity_sigma))]
    fn new(
        corner_frequency_constant: f32,
        corner_frequency_alpha: f32,
        rupture_velocity_fraction: f32,
        rupture_velocity_shallow: f32,
        rupture_velocity_deep: f32,
        rupture_velocity_sigma: f32,
    ) -> PyResult<Self> {
        // c0 multiplies the corner frequency like the taper does; c_alpha only adjusts it.
        for (name, value) in [
            ("corner_frequency_constant", corner_frequency_constant),
            ("corner_frequency_alpha", corner_frequency_alpha),
        ] {
            if !value.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "{name} must be finite; got {value}"
                )));
            }
        }
        if corner_frequency_constant <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "corner_frequency_constant must be positive; got {corner_frequency_constant}"
            )));
        }
        let rupture_velocity = RuptureVelocity {
            frac: rupture_velocity_fraction,
            shallow: rupture_velocity_shallow,
            deep: rupture_velocity_deep,
            rv_sig1: rupture_velocity_sigma,
        };
        check_taper("rupture_velocity_", &rupture_velocity)?;
        Ok(Self {
            inner: SourceParameters {
                czero: corner_frequency_constant,
                calpha: corner_frequency_alpha,
                rupture_velocity,
            },
        })
    }
}

/// The path from source to site shared by every station: which rays, and how duration grows
/// with distance.
#[pyclass(frozen, name = "PathParameters")]
pub struct PyPathParameters {
    inner: PathParameters,
}

#[pymethods]
impl PyPathParameters {
    #[new]
    #[pyo3(signature = (*, rayset, path_duration_model))]
    fn new(rayset: Vec<i32>, path_duration_model: i32) -> PyResult<Self> {
        // Only the checks Python cannot make for itself: this one decodes a non-contiguous
        // integer set that the Rust enum owns.
        let path_duration = PathDurationModel::from_deck(path_duration_model).ok_or_else(|| {
            PyValueError::new_err(format!(
                "path_duration_model {path_duration_model} is not one of 0, 1, 2, 11, 12"
            ))
        })?;
        Ok(Self {
            inner: PathParameters {
                rayset: rayset.into_iter().map(RayType).collect(),
                path_duration,
            },
        })
    }
}

/// The near-surface parameters shared by every station.
///
/// Quarter-wavelength site amplification is always applied and is not a field here.
#[pyclass(frozen, name = "SiteParameters")]
pub struct PySiteParameters {
    inner: SiteParameters,
}

#[pymethods]
impl PySiteParameters {
    #[new]
    #[pyo3(signature = (*, fmax_hz))]
    fn new(fmax_hz: f32) -> Self {
        Self {
            inner: SiteParameters { f_max_hz: fmax_hz },
        }
    }
}

/// The shape of the record to produce.
#[pyclass(frozen, name = "RecordParameters")]
pub struct PyRecordParameters {
    inner: RecordParameters,
}

#[pymethods]
impl PyRecordParameters {
    #[new]
    #[pyo3(signature = (*, duration_s, dt))]
    fn new(duration_s: f32, dt: f32) -> PyResult<Self> {
        // The sample count is `trunc(duration_s / dt)`: a zero `dt` makes it overflow, and a
        // negative, non-finite or too-short value makes it zero -- a silently empty record.
        let positive_finite = |value: f32| value.is_finite() && value > 0.0;
        if !(positive_finite(duration_s) && positive_finite(dt) && duration_s >= dt) {
            return Err(PyValueError::new_err(format!(
                "duration_s and dt must be positive and finite, with duration_s >= dt; \
                 got duration_s={duration_s}, dt={dt}"
            )));
        }
        Ok(Self {
            inner: RecordParameters {
                duration_s,
                dt_s: dt,
            },
        })
    }
}

/// Everything needed to simulate, with nothing about where the inputs came from.
#[pyclass(frozen, name = "HfConfig")]
pub struct PyHfConfig {
    inner: HfConfig,
}

#[pymethods]
impl PyHfConfig {
    #[new]
    #[pyo3(signature = (*, source, path, site, record))]
    fn new(
        source: &PySourceParameters,
        path: &PyPathParameters,
        site: &PySiteParameters,
        record: &PyRecordParameters,
    ) -> Self {
        Self {
            inner: HfConfig {
                source: source.inner.clone(),
                path: path.inner.clone(),
                site: site.inner.clone(),
                record: record.inner.clone(),
            },
        }
    }
}

/// A configured simulation, ready to run stations against.
///
/// Built once per source; the station-independent work — the air layer, the slip-model
/// normalisation, the moment scaling — happens here rather than per station.
///
/// # Threads, not processes
///
/// `run_stations` releases the GIL and takes `&self`, so one of these can be shared across a
/// **dask thread pool**. It is deliberately not picklable: `dask.distributed` would need to
/// send it between processes, and a silent re-normalisation on the far side is a worse
/// failure than a loud one here.
#[pyclass(frozen, name = "Simulator")]
pub struct PySimulator {
    inner: Simulator,
}

#[pymethods]
impl PySimulator {
    #[new]
    #[pyo3(signature = (config, slip_model, velocity_model))]
    fn new(
        config: &PyHfConfig,
        slip_model: &PySlipModel,
        velocity_model: &PyVelocityModel,
    ) -> PyResult<Self> {
        Simulator::new(&config.inner, &slip_model.inner, &velocity_model.input)
            .map(|inner| Self { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Simulate a batch of stations.
    ///
    /// Returns acceleration in cm/s^2, shaped `(3, n_station, n_time)` with components
    /// ordered 090/000/vertical.
    #[pyo3(signature = (*, latitude_deg, longitude_deg, station_seed, kappa_s,
                        q_frequency_exponent))]
    fn run_stations<'py>(
        &self,
        py: Python<'py>,
        latitude_deg: PyReadonlyArray1<f32>,
        longitude_deg: PyReadonlyArray1<f32>,
        station_seed: PyReadonlyArray1<u64>,
        kappa_s: PyReadonlyArray1<f32>,
        q_frequency_exponent: PyReadonlyArray1<f32>,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        // `as_slice` is the one check Rust must own: it fails for a non-contiguous array,
        // which Python cannot see from the outside.
        let (latitude, longitude, seeds, kappa, q_exponent) = (
            latitude_deg.as_slice()?,
            longitude_deg.as_slice()?,
            station_seed.as_slice()?,
            kappa_s.as_slice()?,
            q_frequency_exponent.as_slice()?,
        );

        let station_count = latitude.len();
        let waveform: Array3<f32> = py.detach(|| {
            let ndata = self.inner.ndata();
            let mut waveform = Array3::zeros((COMPONENT_COUNT, station_count, ndata));

            for (index, ((((&stlat, &stlon), &seed), &kappa_s), &q_exponent)) in latitude
                .iter()
                .zip(longitude)
                .zip(seeds)
                .zip(kappa)
                .zip(q_exponent)
                .enumerate()
            {
                let sim = self.inner.run(
                    Station {
                        latitude: stlat,
                        longitude: stlon,
                        name: format!("station-{index}"),
                        kappa_s,
                        q_exponent,
                    },
                    seed,
                );
                // `sim.acc` is already (n_components, n_time), so this is a row copy per
                // component into the batch's station slot.
                for (component, trace) in sim.acc.rows().into_iter().enumerate() {
                    waveform.slice_mut(s![component, index, ..]).assign(&trace);
                }
            }

            waveform
        });
        Ok(waveform.into_pyarray(py))
    }
}

#[pymodule]
#[pyo3(name = "_hf_simulation")]
fn hf_simulation(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFaultSegment>()?;
    m.add_class::<PySlipModel>()?;
    m.add_class::<PyVelocityModel>()?;
    m.add_class::<PySourceParameters>()?;
    m.add_class::<PyPathParameters>()?;
    m.add_class::<PySiteParameters>()?;
    m.add_class::<PyRecordParameters>()?;
    m.add_class::<PyHfConfig>()?;
    m.add_class::<PySimulator>()?;
    Ok(())
}
