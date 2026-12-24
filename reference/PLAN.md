# Bringing the high-frequency code down

`reference/hf.py` is the whole method in under 400 lines of numpy. This plan makes it the
package, moves one loop to Rust, and deletes the port.

## Where we are

| | lines, with comments and unit tests |
|---|---|
| `crates/hb_high/src` | 6,350 |
| Rust tests and benches | 3,490 |
| `src-rust` bindings | 630 |
| `hf_simulation` | 900 |
| `reference/hf.py` | 355 |

The port kept the Fortran's structure so its output could be checked sample by sample. That
job is done. What remains is the cost: draw order, `f32` summation order and transform
lengths are all load-bearing, so no part can be simplified alone.

## Evidence that it is enough

`reference/compare.py` runs both codes on the same inputs and compares mean log intensity
measures: PGA, PGV, Arias, Ds5-95, FAS bands to 40 Hz, and pSA from 0.05 to 2 s.

| case | seeds | FAS above 1 Hz, largest difference | PGA, largest |
|---|---|---|---|
| Mw 5.0, 20 km | 1000 | 1.7% | 1.3% |
| Mw 6.5, 40 km | 1000 | 1.2% | 1.7% |
| Mw 6.5, above the fault | 600 | 1.6% | 0.7% |
| two planes, 180 km | 300 | 1.6% | 1.8% |
| Alpine, 2,827 sources | 16 | 2.8% (noise about 2.5%) | 8.8% (noise about 5%) |

Two small differences are probably real. Ds5-95 is 0.3-1.5% shorter in every case with
enough seeds, and some measures below 0.5 Hz are about 3% higher.

Not tested: correlation between frequencies or stations, `vs_moho` truncation, and a real multi-segment
rupture.

## The model

**A rupture is a table of point sources.** Position, area, mechanism, moment, rupture time,
rupture speed and stress drop, one row each. There are no segments, grid orders or
hypocentre offsets in the core. Planes and stoch files become tables in an adapter. Fault
roughness, or a mechanism that varies over the fault, is then only different numbers.

**Everything up to synthesis is array maths. Synthesis is one loop.**

    sources, layers, station
      -> rays, radiation, corner, duration      numpy, one row per source
      -> windowed noise x spectrum, summed      Rust, one loop
      -> record (component, time)

### What each generalisation replaces

| Now | Becomes | Why it is the same model |
|---|---|---|
| Frankel's factor times a Brune spectrum, with paired strengths | One Brune spectrum: a moment and a corner | The factors cancel exactly |
| `sqrt(N)`, a moment threshold, one subfault size per run | `m_i sqrt(A / a_i)` | Equal areas give `m_i sqrt(N)`. Sources may differ in size: 2 km, 1 km and mixed dicing agree above 1 Hz |
| Cagniard path, branch cuts, bisection, traversal counts, air layer, interface nudges | Newton's method on a concave function | Same stationary ray. It converges without a bracket |
| 10,000 random draws per source for the horizontals' radiation | A quadratic form in the moment tensor | It is the average those draws estimate |
| Constants 0.63 and 0.71 | Nothing | They cancelled |
| Site table on 20 frequencies, then interpolated | The same integral at every frequency | The table approximated it |
| Transform ladder, plan cache, shortened-window correction, placement, end taper | One buffer per record, summed in the frequency domain, one inverse transform | Noise past the record's end is never made |
| `geographiclib-rs` | `pyproj.Geod` | The same algorithm, and the workflow already installs pyproj |
| Rupture-velocity bands and overrides per segment | `rupture_speed_km_s` per source | The taper is one `np.interp` over depth |
| Five numbered duration models | A `PathDuration` table | They were all piecewise linear |

The `sqrt(N)` that `PHYSICS.md` section 9 calls a departure has a reason. The sources have
independent phases, so they add in quadrature, and `sqrt(N)` is what makes N equal sources
sum to the whole moment. G&P's `N` would suit a coherent sum. The document should say so.

### What goes, with nothing in its place

- `fmax_hz`: ignored whenever kappa is positive (#20).
- Straight rays and Moho reflections: nobody uses them, and the reflection's vertical cone
  is wrong (#77). A reflection could return as another row of leg
  lengths in `trace`.
- Inputs that are never read: `rise_time_s`, `hypocentre_along_strike_km`, Vp and Qp.
- `Census` and `Clipping`: computed for every station and never exposed to Python.
- The `WESTERN_US` and `EASTERN_NORTH_AMERICA` durations: hand-adjusted, no source.

## Where Rust earns its place

On the Alpine rupture at dt 0.01 s, one station takes 6.0 s in numpy and 3.5 s in today's
Rust. Tracing and radiation are 0.27 s of the numpy time. Nearly all the rest is the loop in
`simulate`, so that loop is the only kernel, stateless like those in `rupture_generator`:

    synthesise(start_s, window_s, level, corner_hz, t_star_s, radiation, gain_index, gains,
               path_frequency, kappa_s, dt_s, n_lead, n_record, seed) -> (3, n_record)

Each source draws from its own stream, keyed by station seed and row. A source that misses
the record can then be skipped without moving the others. The kernel may use shorter
transforms per source if that is faster, as a private choice tested against numpy.

## Target layout

    hf_simulation/
      sources.py     Sources, corner frequencies, planes to sources
      medium.py      Layers, geodesic, trace, site_gain
      radiation.py   moment tensors and the conical average
      duration.py    PathDuration and the published tables
      simulate.py    simulate, station seeds
      _kernels.pyi
    crates/kernels/  synthesise
    tests/

Budget: 500 lines of Python, 300 of Rust, and tests smaller than the two together.

## Getting there

Replace, don't refactor. The golden files pin every intermediate value, so each step of a
gradual clean-up would mean re-recording them and arguing equivalence again. This argues it
once.

1. **Land the reference.** `hf.py` with property tests: travel time against a straight ray
   in a uniform medium, radiation against Aki & Richards, unit window energy, no site gain in
   a uniform column, dicing invariance. `compare.py` stays until step 5. Nothing users see
   changes.
2. **Make it the package.** Split `hf.py` into the layout above, add the plane adapter and
   validation at the boundary, expose it beside the old API, and add `pyproj` to its dependencies.
3. **Add the kernel.** Same inputs and the same statistics as the numpy loop, which stays as
   the test oracle. Gate: no slower than today on the Alpine case, with the target of beating
   it. If it can't, find out why before going on.
4. **Switch the workflow.** `hf-sim` builds a `Sources` table. Run old and new over the
   validation events and compare residuals, including the correlation between stations.
   Gate: within the 2% band, apart from the changes decided below.
5. **Delete.** `hb_high`, the old bindings and wrappers, `harness`, the golden files and
   `compare.py`, in one pull request and a new release. Cut `PHYSICS.md` to the physics.

Pause new work on `hb_high` until step 5. #6, #20 and #77 disappear with the code they
describe, along with PR #61. #32 is fixed here, since `simulate` rounds the sample count, so
PR #64 is only needed if there is a release before step 4.

## Decided, 25 December 2026

- **Duration past 270 km** follows Boore & Thompson (2014) as published, 0.156 s/km.
  Production repeated the last slope, 0.177.
- **Rupture-speed scatter** is drawn once per event, by whoever makes the sources, instead
  of once per station. One station's statistics hold, but stations become correlated.
- **Geometry** stays on WGS84 geodesics, with longitude, latitude and true bearings. They come from `pyproj.Geod`. A
  projected CRS is not part of this work.
- **Rays** other than the direct one are removed, and `fmax_hz` with them. The workflow's
  `rayset` and `fmax_hz` settings go in step 4.
