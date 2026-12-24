# hf-simulation

Stochastic high-frequency seismogram generation: a Rust port of EMOD3D's
`hb_high_v6.0.3` (`BINMOD` + `VERSION1`), exposed to Python as a batched API.

```python
import numpy as np
from hf_simulation import (
    FaultSegment,
    HfConfig,
    RecordParameters,
    SlipModel,
    Simulator,
    VelocityModel1D,
    station_seeds,
)

# The four groups mirror the simulation core's own decomposition, so a
# configuration written down elsewhere deserialises straight into this.
config = HfConfig(record=RecordParameters(duration_s=40.0))

# Built once per source: the air layer, the slip-model normalisation and the
# moment scaling do not depend on where the receiver is.
simulator = Simulator(SlipModel([segment]), velocity_model, config)

waveform = simulator.run_stations(  # (3, n_station, n_time), cm/s²
    latitude_deg=latitudes,
    longitude_deg=longitudes,
    station_seed=station_seeds(1234, station_names),
    kappa_s=kappas,  # one per station
    q_frequency_exponent=q_exponents,
)
```

## Installation

```
pip install hf-simulation            # core: numpy only
pip install "hf-simulation[xarray]"  # adds hf_simulation.dataset.to_dataset
```

## Status

Statistically equivalent to the production Fortran: intensity-measure means agree within
±2% at 373 of 375 endpoints tested (0 disagree; the remaining two are undetermined for want
of sample size). Distribution shape agrees within ±4% on the 5th/50th/95th percentiles, and
inter-frequency correlation passes Holm-corrected at 0 of 15. Each test is reported beside
a null control — the same test with both sides drawn from the same program — so its
false-alarm rate is measured rather than assumed. On the null, the shape test flags 11 of
375 at ±2% and none at ±4%, which is why the shape band is ±4%.

Output is not bit-identical to the Fortran: the FFT, the gamma function, the geodesic
(WGS84), the pi constants and the RNG seeding all differ, and a few defects in the original
are fixed. Each difference was checked statistically against the production output.

## The batched interface

`Simulator.run_stations` takes arrays of station coordinates and seeds, plus the
per-station site and path parameters (`kappa_s`, `q_frequency_exponent`), and
returns every station at once. Everything else in `HfConfig` — including `fmax_hz`,
the ray set and the path-duration model — is shared by the whole run. The stress
parameter is per subfault: each `FaultSegment` takes a `stress_drop_bars` grid alongside
`moment_n_m`, its subfaults' seismic moments (N·m). The caller computes the moments, from the
rigidity its rupture was generated with; the 1-D velocity model is not used for this. The rupture-velocity taper is the event's, unless a `FaultSegment` is
given its own `rupture_velocity`. A station's seed is a `uint64` derived by
`station_seeds` through `numpy.random.SeedSequence` from a root seed and the
station name, so stations are independent. Three properties follow, all of them
tested:

- **station order changes no waveform** — so dask rechunking is free;
- **simulating a subset equals slicing the whole batch** — so a failed run is
  resumable;
- **a batch of one equals that station inside a batch.**

The GIL is released for the whole batch, so it parallelises under a dask thread
pool. There is deliberately no internal thread pool: two schedulers competing for
the same cores oversubscribe them.

## Regional calibration

The package has no built-in region. Distance and azimuth are WGS84 geodesics computed
from latitude and longitude, there is no map projection, and the package contains no
velocity model: the caller supplies the 1-D model, κ and the Q exponent. The module
docstring's example uses coordinates in Canterbury, New Zealand, but the location is only
an example.

What is New Zealand specific is some defaults, and some values the docstrings quote as
"production". "Production" in this repository means the New Zealand runs of the original
Fortran that this port reproduces (see [Status](#status)). A production value is the
value those runs used, not a recommendation for another region.

### Inputs to set for a new region

| Input | Where | Default | What to do |
|---|---|---|---|
| 1-D velocity model: layer thickness, Vp, Vs, density, Qp, Qs | `VelocityModel1D` | none, required | Use a crustal model for the region. Qp and Qs are each layer's Q₀ in `Q(f) = Q₀ f^x`. |
| κ (near-surface attenuation), s | `Simulator.run_stations(kappa_s=...)` | none, required, one per station | Production uses 0.045 s. Use a regional or site-specific κ. |
| Q frequency exponent `x` | `Simulator.run_stations(q_frequency_exponent=...)` | none, required, one per station | Production uses 0.6. Use a regional value. |
| Rupture-velocity taper multipliers | `RuptureVelocity.shallow`, `RuptureVelocity.deep` | 0.6 and 0.6 | Not the published values (see below), so set them explicitly. The published values are 0.7 and 0.7. |
| Path-duration model | `PathParameters.path_duration_model` | `GRAVES_PITARKA_2010` | Choose a model for the tectonic setting. Production runs `BOORE_THOMPSON_2014` (active crustal regions); `BOORE_THOMPSON_2015` is for stable continental regions. |

The package does not check whether a value suits the region, so a value left at its
default runs without a warning.

### Where each default comes from

| Parameter | Default | Source |
|---|---|---|
| `RuptureVelocity.fraction` | 0.8 | Published: Graves and Pitarka (2010), rupture speed 80% of the local shear-wave velocity. |
| `RuptureVelocity.shallow` | 0.6 | **Local production value.** Graves and Pitarka (2010) give 70% (0.7) for the shallow weak zone; 0.6 is the locally calibrated value production uses. |
| `RuptureVelocity.deep` | 0.6 | **Production value, not the published one.** Graves and Pitarka (2015) give a 30% reduction (0.7). |
| `RuptureVelocity.sigma` | 0.1 | The production value. This repository does not record a published source. |
| `SourceParameters.corner_frequency_constant` | 2.0 | Published: Graves and Pitarka (2015). The 2010 paper used 2.1, and so did the one production realisation whose settings this repository records (`crates/hb_high/benches/alpine.rs`). |
| `SourceParameters.corner_frequency_alpha` | 0.1 | The production value: the realisation in `benches/alpine.rs` leaves it at the "use the default" sentinel, which stands for 0.1. This repository does not record a published source. |
| `PathParameters.rayset` | `(Ray.DIRECT,)` | The direct ray only, as production runs. Not a regional choice. |
| `PathParameters.path_duration_model` | `GRAVES_PITARKA_2010` | Published: Graves and Pitarka (2010) eq. 17, slope 0.063 s/km. Production does **not** use this default; it runs `BOORE_THOMPSON_2014`. `WESTERN_US` and `EASTERN_NORTH_AMERICA` have no published source (hand-adjusted slopes). |
| `SiteParameters.fmax_hz` | 10.0 | The value the production realisation in `benches/alpine.rs` used. This repository does not record a published source. |
| `RecordParameters.dt` | 0.005 s | A numerical choice, not a physical one. |

`PHYSICS.md` §9 lists where the method itself departs from the published papers to match
production. None of those departures is regional.

## Tests

```
pytest                     batch invariants, seeding properties, the stub, doctests
cargo test --workspace     properties, kernel goldens, end-to-end snapshot
cargo clippy --workspace   zero warnings, enforced in CI
cargo bench                per-fault-size timings (HB_BENCH_SLOW=1 for alpine)
```

`crates/hb_high/tests/snapshot.rs` pins the whole pipeline against
`harness/golden/snapshot.txt` using a frozen draw source. It fails by design
when a change alters the draw structure (count, order or generator), because
such a change needs a statistical check rather than a sample comparison.
Re-record with `UPDATE_SNAPSHOT=1` and say why in the commit message.

CI runs the Rust tests in both debug and release, which must agree with each
other: a disagreement means the output depends on optimisation-level float
behaviour.

`uvx lefthook install` sets up git hooks that mirror CI: autofixes on commit,
and the lint, format, type and docstring gates on push.

## Scope

Python owns every file format; read `.stoch` slip models and velocity models
with `source_modelling.stoch.StochFile` and
`workflow.realisations.HFVelocityModel1D`. EMOD3D itself is not modified by
this project.
