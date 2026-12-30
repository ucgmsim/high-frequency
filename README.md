# hf-simulation

Stochastic high-frequency ground motion from a finite fault: the method of Graves & Pitarka
(2010, 2015), in numpy. [PHYSICS.md](PHYSICS.md) explains it.

## Install

```sh
pip install hf-simulation
```

## Use

```python
import numpy as np
import hf_simulation as hf

sources = hf.Sources(...)  # the rupture, one entry per point source
layers = hf.Layers(...)  # the 1-D velocity model
seeds = hf.station_seeds(1234, names)

record = hf.simulate(  # (component, time), cm/s²
    sources,
    layers,
    hf.Station(172.63, -43.53, kappa_s=0.045, q_exponent=0.6),
    hf.BOORE_THOMPSON_2014,
    duration_s=40.0,
    dt_s=0.01,
    rng=np.random.default_rng(seeds[0]),
    c0=2.1,
    c_alpha=0.1,
)
```

`help(hf_simulation)` has an example that runs as it stands.

**A rupture is a table of point sources.** Each has a position, area, mechanism, moment,
rupture time, rupture speed and stress drop. The fields of `Sources` broadcast, so a shared
value can be a scalar and a fault can stay as grids. `plane_centres` finds the true centres
of the cells of a plane from the middle of its top edge, `rupture_speed_fraction` slows
rupture in the weak zones, `scatter_rupture_speed` varies it at random, and `concatenate`
joins planes. The caller works out the moments. The 1-D model is not used for that.

**`simulate` does one station.** Give each station the generator its seed makes, and the
order of the stations, or how they are split between workers, changes nothing. Run many at
once with one process or thread per core, and set `OPENBLAS_NUM_THREADS=1` first (or
your BLAS's equivalent), or the workers compete for cores.

**The ground is a `Medium`.** `Layers` is the 1-D model, and the only one in the package.
`simulate` takes any object with the same three methods, so a 3-D model can replace it:

| Method | Answers |
|---|---|
| `properties_at(sources)` | Shear-wave speed and density at each source |
| `trace(sources, station)` | `Rays`: length, travel time, t*, and direction at the source |
| `site_gain(sources, station, frequency_hz)` | Gain from each source to the station |

## Choosing values

The package has no region built in, and does not check whether a value suits yours.

| Input | Default | Where the value comes from |
|---|---|---|
| `Layers` | none | Use a crustal model for the region. `qs` is Q₀ in `Q(f) = Q₀ f^x`. |
| `Station.kappa_s` | none | New Zealand production uses 0.045 s. |
| `Station.q_exponent` | none | New Zealand production uses 0.6. |
| `path_duration` | none | Production uses `BOORE_THOMPSON_2014`, for active crustal regions. `BOORE_THOMPSON_2015` is for stable continental regions. |
| `c0` | none | Graves & Pitarka (2015) use 2.0. Their 2010 paper and production use 2.1. |
| `c_alpha` | none | Production uses 0.1. No published source is recorded here. |
| `rupture_speed_fraction(fraction=)` | 0.8 | Graves & Pitarka (2010). |
| `rupture_speed_fraction(shallow=)` | 0.6 | New Zealand's calibrated value. Published: 0.7. |
| `rupture_speed_fraction(deep=)` | 0.6 | Production. Published (2015): 0.7. |
| `scatter_rupture_speed(sigma=)` | 0.1 | Production. No published source is recorded here. |

## History

This replaces a Rust port of EMOD3D's `hb_high_v6.0.3`. [PLAN.md](PLAN.md) has the
comparison between them, the timings, and what is left to do.

## Develop

```sh
uv sync --all-extras --dev
uv run pytest
uvx lefthook install  # git hooks that run CI's checks
```
