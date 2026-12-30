# hf-simulation

![Peak acceleration across the South Island from an Alpine Fault rupture, with the records at four towns](https://raw.githubusercontent.com/ucgmsim/high-frequency/master/docs/images/alpine_shaking.png)

*High-frequency shaking from a rupture of the Alpine Fault, one of the slip models of
CyberShake New Zealand: 2,827 point sources, and 1,526 stations 10 km apart. The rupture
starts at the star and runs north-east at 2.8 km/s, a speed chosen for this picture. The
ground is the 1-D model. `docs/shaking.py` draws it again.*

Stochastic high-frequency ground motion from a finite fault, for use above about 1 Hz beside
a low-frequency simulation. It is the method of Graves and Pitarka
([2010](https://doi.org/10.1785/0120100057),
[2015](https://doi.org/10.1785/0220140101)), as in `hb_high` of the
[SCEC Broadband Platform](https://github.com/SCECcode/bbp) (BBP), rewritten in numpy.

- **One draw for each record.** The noise of all sources is drawn as one Gaussian process, so
  2,827 sources take 0.2 s a station.
- **Ground in one or three dimensions.** Rays bend through a 3-D velocity model, or cross flat
  layers.
- **Any mixture of sources.** A rupture is a table, and its sources can differ in size.
- **Records that repeat.** A station's record depends on its seed, and not on the other
  stations or on how they are split between workers.
- **Only numpy and pyproj.** There is nothing to compile.

[PHYSICS.md](PHYSICS.md) explains the method, and why the code takes the form it does.

![The shaking spreads across the South Island as the rupture runs north-east](https://raw.githubusercontent.com/ucgmsim/high-frequency/master/docs/images/alpine_shaking.gif)

*The same rupture as it happens. The fault turns black as it breaks. Shaking is strongest
beside the rupture front, and lasts longer the farther away it is.*

---

## Install

```sh
pip install hf-simulation
```

It needs Python 3.12 or newer.

---

## Quick start

```python
import numpy as np
import hf_simulation as hf

# A magnitude 6 rupture: a plane of 5 by 6 cells, each 2 km square.
rng = np.random.default_rng(1)
longitude, latitude, depth = hf.plane_centres(
    172.0,
    -43.5,
    strike_deg=40.0,
    dip_deg=60.0,
    top_depth_km=3.0,
    cell_length_km=2.0,
    cell_width_km=2.0,
    shape=(5, 6),
)
speed = hf.rupture_speed_fraction(depth, hypocentre_depth_km=3.0)
sources = hf.Sources(
    longitude_deg=longitude,
    latitude_deg=latitude,
    depth_km=depth,
    area_km2=4.0,
    strike_deg=40.0,
    dip_deg=60.0,
    rake_deg=90.0,
    moment_n_m=1.1e18 / 30,
    rupture_time_s=np.hypot(*np.indices((5, 6))) * 2.0 / 2.8,
    rupture_speed_fraction=hf.scatter_rupture_speed(speed, rng=rng),
    stress_drop_bars=50.0,
)

# The ground, from the top down.
layers = hf.Layers(
    thickness_km=np.array([0.5, 5.0, 0.0]),
    vs_km_s=np.array([1.0, 3.0, 3.6]),
    density_g_cm3=np.array([2.1, 2.6, 2.8]),
    qs=np.array([50.0, 150.0, 180.0]),
)

# One station. The record is (component, time) in cm/s²: east, north and vertical.
seed = hf.station_seeds(1234, ["CHCH"])[0]
record = hf.simulate(
    sources,
    layers,
    hf.Station(172.3, -43.4, kappa_s=0.045, q_exponent=0.6),
    hf.BOORE_THOMPSON_2014,
    duration_s=40.0,
    dt_s=0.01,
    rng=np.random.default_rng(seed),
    c0=2.1,
    c_alpha=0.1,
)
```

**Many stations.** `simulate` does one. Run many at once with a process for each core, and set
`OPENBLAS_NUM_THREADS=1` first (or your BLAS's equivalent), or the workers compete for cores.

**The rupture.** The fields of `Sources` broadcast, so a shared value can be a scalar and a
fault can stay as grids. `concatenate` joins planes. The caller works out the moments and the
rupture times.

**The site.** The gain is that of the velocity model you give. An adjustment for Vs30 is left to
the caller, as is the merge with low frequencies.

---

## Ground in three dimensions

![Rays bend from 12 km down to a station in the Canterbury basin, and 10 Hz motion fades as the basin deepens](https://raw.githubusercontent.com/ucgmsim/high-frequency/master/docs/images/basin_rays.png)

*A section through the New Zealand Community Velocity Model (NZCVM) at the edge of the
Canterbury basin. Top: rays to one station, at true proportions. Middle: the box, with depth
stretched 2.3 times. Bottom: what is left of 10 Hz motion at stations along the
section, after the loss on the path. In NZCVM it follows the basin. The 1-D model, which has a
Q of its own, knows only the distance. `docs/rays.py` draws it again.*

`simulate` takes any ground with three methods. `Layers` is a 1-D model, and `GridMedium` a 3-D
one, which the caller fills with the slowness, density and Q of a grid:

| Method | Answers |
|---|---|
| `properties_at(sources)` | Shear-wave speed and density at each source |
| `trace(sources, station)` | `Rays`: length, travel time, t\*, and direction at the source |
| `site_gain(sources, station, frequency_hz)` | Gain from each source to the station |

```python
import pyproj

# The levels of the grid, and finer samples of the velocity model to average onto them.
levels = np.array([0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0])
samples = np.union1d(levels, np.arange(0.0, 30.0, 0.05))
weights = hf.level_weights(samples, levels).T


def basin(east_km, north_km, depth_km):  # your velocity model goes here
    floor = 1.5 * np.exp(-((east_km - 1540.0) ** 2 + (north_km - 5190.0) ** 2) / 200.0)
    return np.where(depth_km < floor, 0.9, np.minimum(2.5 + 0.1 * depth_km, 3.6))


east, north = np.arange(1500.0, 1580.0), np.arange(5150.0, 5230.0)  # km, 1 km apart
vs = basin(*np.meshgrid(east, north, samples, indexing="ij"))
slowness = (1.0 / vs) @ weights
station = hf.Station(172.3, -43.4, kappa_s=0.045, q_exponent=0.6)
here = pyproj.Transformer.from_crs(4326, 2193, always_xy=True).transform(172.3, -43.4)
column = basin(here[0] / 1e3, here[1] / 1e3, samples)

ground = hf.GridMedium(
    crs=pyproj.CRS(2193),
    corner_km=(east[0], north[0]),
    step_km=1.0,
    depth_km=levels,
    slowness_s_km=slowness,
    density_g_cm3=np.full(slowness.shape, 2.6),
    qs=slowness / ((1.0 / vs / (50.0 * vs)) @ weights),  # Q = 50 Vs
    columns={
        (172.3, -43.4): hf.Column(samples, 1.0 / column, np.full(samples.size, 2.6))
    },
)
print(ground.trace(sources, station).t_star_s.mean())
```

Pass `ground` to `simulate` in place of `layers`. For a real basin, use columns 200 m apart, and
levels 50 m apart at the surface. PHYSICS.md section 8 has the errors for other choices.

---

## Differences from the SCEC BBP

Checked against `hb_high_v6.0.5` and the settings in `hfsims_cfg.py`, as of the BBP's July 2022
commit `fbf1b3f`.

### The same model, worked out another way

![One draw gives the same spectrum and envelope as a sum over sources](https://raw.githubusercontent.com/ucgmsim/high-frequency/master/docs/images/one_draw.png)

*A Mw 6.6 rupture of 112 sources, done both ways. The records differ, because they are random.
The means of 300 agree: the overall level is within 0.2%. `docs/one_draw.py` draws it again.*

| | BBP | Here |
|---|---|---|
| Noise | A window and a transform for each source | One Gaussian process with the covariance of the sum |
| Source spectrum | A Brune spectrum times Frankel's factor | The Brune spectrum that this is equal to |
| Horizontal radiation | The mean of 1,000 random draws for each source | The integral that they estimate |
| Site gain | Interpolated from 20 frequencies | Worked out at 300 |
| Subfaults | One average size for the fault | Each source has its own area. Equal areas give the BBP's √N |

### Changes to the model

| | BBP | Here |
|---|---|---|
| Length of a source's noise | Its duration: source plus path | 2.12 times that, as New Zealand production does |
| Ground | 1-D | 1-D or 3-D |
| Rays | Direct, and one reflected from the Moho | Direct |
| Scatter of rupture speed | Drawn again for each station | Drawn once for the event, so stations share it |
| Path duration past 270 km, active crust | 0.177 s/km, the last slope of the table | 0.156 s/km, as Boore and Thompson (2014) publish |
| Power of the noise | Each source's noise is scaled to have exactly unit power | Unit power on average, so records vary a little more |
| Start of a window | No earlier than half the travel time | No limit |

The first of these matters most. The energy is the same, so noise that lasts longer is weaker.
For three pairs of rupture and station, 12 to 172 km apart, the BBP's length gives a peak
acceleration 16 to 25% higher, and a 5-95% significant duration of 54 to 62% as long.

### Left to the caller

| | BBP | Here |
|---|---|---|
| Stress drop | 50 bars, adjusted for the rupture's area and magnitude | `stress_drop_bars`, for each source |
| Rupture speed over shear-wave speed | Drawn for the event, 0.675 to 0.875 | `rupture_speed_fraction`, 0.8 by default |
| Q₀ | 57 + 34 Vs, with Vs in km/s | `qs` |

---

## Choosing values

The package has no region built in, and does not check whether a value suits yours.
"Production" is the
[ucgmsim workflow](https://github.com/ucgmsim/workflow) for New Zealand.

| Input | Default | Production | BBP | Published |
|---|---|---|---|---|
| `Station.kappa_s` | none | 0.045 s | 0.04 s | |
| `Station.q_exponent` | none | 0.6 | 0.6 | |
| `path_duration` | none | `BOORE_THOMPSON_2014` | the same, for active crust | `BOORE_THOMPSON_2015` is for stable continents |
| `c0` | none | 2.1 | 2.0 | 2.1 (2010), 2.0 (2015) |
| `c_alpha` | none | 0.1 | 0.1 | |
| `rupture_speed_fraction(fraction=)` | 0.8 | 0.8 | 0.675 to 0.875 | 0.8 (2010) |
| `rupture_speed_fraction(shallow=)` | 0.6 | 0.6 | 0.6 | 0.7 (2010) |
| `rupture_speed_fraction(deep=)` | 0.6 | 0.6 | 0.6 | 0.7 (2015) |
| `scatter_rupture_speed(sigma=)` | 0.1 | 0.1 | 0.1 | |

The years are Graves and Pitarka's papers.

---

## Speed

On one core of an i5-12400F, at 0.01 s:

| Rupture | Sources | Rust port of `hb_high` | This |
|---|---|---|---|
| Mw 5.0 | 9 | 1.8 ms a station | 5.4 ms |
| Mw 6.5 | 126 | 42 ms | 24 ms |
| Alpine Fault | 2,827 | 3,400 ms | 230 ms |

These are for the 1-D model. A 3-D grid adds about 0.07 ms a source. [PLAN.md](PLAN.md)
has more cases, and the comparison of the results.

---

## Known limits

- **Steep basin walls.** The tracer finds the quickest path near an arc, and not always the
  quickest of all. In a made-up basin with a vertical wall and rock four times as fast, half
  the rays to a station 200 m inside the wall arrive over 17% late. The effect fades within
  about 2 km. At five of the sharpest stations of the Canterbury basin, 99% are less than 2.1%
  late.
- **Flat ground.** Depths are below the surface, so there is no topography.
- **One arrival.** There are no reflections, surface waves or basin resonance. Those are for the
  low-frequency simulation.
- **Independent stations.** Two stations side by side get unrelated noise.

---

## Develop

```sh
uv sync --all-extras --dev
uv run pytest
uvx lefthook install  # git hooks that run CI's checks
```

The tests state what the physics and the mathematics require, such as Snell's law and Aki's
scaling, and look for counterexamples with Hypothesis.

## Licence

[MIT](LICENSE), with the notice of `hb_high`, which earlier versions were a port of.
