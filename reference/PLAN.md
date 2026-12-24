# Bringing the high-frequency code down

`reference/hf.py` is the whole method in 400 lines of numpy. This plan makes it the package
and deletes the port. No Rust is left: see "Speed".

## Where we are

| | lines, with comments and unit tests |
|---|---|
| `crates/hb_high/src` | 6,350 |
| Rust tests and benches | 3,490 |
| `src-rust` bindings | 630 |
| `hf_simulation` | 900 |
| `reference/hf.py` | 400 |

The port kept the Fortran's structure so its output could be checked sample by sample. That
job is done. What remains is the cost: draw order, `f32` summation order and transform
lengths are all load-bearing, so no part can be simplified alone.

## Evidence that it is enough

`reference/compare.py` runs both codes on the same inputs and compares mean log intensity
measures: PGA, PGV, Arias, Ds5-95, FAS bands to 40 Hz, and pSA from 0.05 to 2 s.

| case | seeds | FAS above 1 Hz, largest difference | PGA, largest |
|---|---|---|---|
| Mw 5.0, 20 km | 1000 | 1.2% | 0.8% |
| Mw 6.5, 40 km | 600 | 1.9% | 0.7% |
| Mw 6.5, above the fault | 400 | 1.5% | 0.6% |
| two planes, 180 km | 600 | 1.1% | 1.4% |
| Alpine, 2,827 sources | 24 | 3.2% (noise 1.1%) | 7.0% (noise 3.5%) |

Two small differences are probably real. Ds5-95 is 0.2-1.9% shorter in every case, and the
two-plane case is 3-5% higher at 0.1-0.2 Hz, far below where the low frequencies take over.

Not tested: correlation between frequencies or stations, `vs_moho` truncation, and a real multi-segment
rupture.

## The model

**A rupture is a table of point sources.** Position, area, mechanism, moment, rupture time,
rupture speed and stress drop, one row each. There are no segments, grid orders or
hypocentre offsets in the core. Planes and stoch files become tables in an adapter. Fault
roughness, or a mechanism that varies over the fault, is then only different numbers.

**Everything is array maths, with one row per source and no loop over them.**

    sources, layers, station
      -> rays, radiation, corner, duration      one row per source
      -> a few shared spectra, and the covariance of the noise into each over time
      -> record (component, time)

### Synthesis without the loop

The obvious synthesis draws windowed noise for each source, filters it, and adds it up. That
is one transform per source, and it is where both codes spent their time. But the sum of
independent Gaussian processes is Gaussian, so only its covariance matters:

1. The sources' spectra differ only in corner, t* and layer. An SVD finds 6 to 14 spectra
   `B_k` that make up all of them, `A_i(f) = sum_k c_ik B_k(f)`, for 9 to 2,827 sources.
2. The noise into each `B_k` is white, with covariance `C(t) = sum_i R_i^2 w_i(t)^2 c_i c_i^T`
   between them. `w_i` is source i's window and `R_i` its amplitude.
3. Draw that noise, filter each part by its `B_k`, and add. It takes one transform per `B_k`.

This is the same random process, not a cheaper model. Two numbers set the error, measured
against the exact expected power at each time and frequency. With `TOLERANCE` at 1e-4 the
spectra are right to about 0.2%. With `WINDOW_STEPS` at 100 the power is right to 0.6%
wherever it is above a tenth of its peak, and to 1.3% above a hundredth.

What is lost: a source has no noise stream of its own. Changing one source changes the whole
realisation slightly for the same seed, though not its statistics.

### What each generalisation replaces

| Now | Becomes | Why it is the same model |
|---|---|---|
| Frankel's factor times a Brune spectrum, with paired strengths | One Brune spectrum: a moment and a corner | The factors cancel exactly |
| `sqrt(N)`, a moment threshold, one subfault size per run | `m_i sqrt(A / a_i)` | Equal areas give `m_i sqrt(N)`. Sources may differ in size: 2 km, 1 km and mixed dicing agree above 1 Hz |
| Cagniard path, branch cuts, bisection, traversal counts, air layer, interface nudges | Newton's method on a concave function | Same stationary ray. It converges without a bracket |
| 10,000 random draws per source for the horizontals' radiation | A quadratic form in the moment tensor | It is the average those draws estimate |
| Constants 0.63 and 0.71 | Nothing | They cancelled |
| Site table on 20 frequencies, then interpolated | The same integral at 300 frequencies | A finer table of the same thing |
| One noise window and transform per source | The covariance of their sum | Independent Gaussian processes add to a Gaussian process |
| Transform ladder, plan cache, shortened-window correction, placement, end taper | One buffer per record | Noise past the record's end is never made |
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

## Speed

Milliseconds of wall time per station at dt 0.01 s, on a 6-core i5-12400F, with BLAS held to
one thread:

| case | sources | Rust, 1 thread | numpy, 1 thread | Rust, 6 threads | numpy, 6 threads |
|---|---|---|---|---|---|
| Mw 5.0 | 9 | 1.8 | 5.4 | 0.32 | 2.75 |
| Mw 6.5 | 126 | 42 | 24 | 7.7 | 6.9 |
| two planes | 208 | 116 | 44 | 21 | 11 |
| Alpine | 2,827 | 3,400 | 230 | 630 | 67 |

Rust does a transform per source and numpy does not, so large ruptures gain most and very
small ones lose. For a Mw 5 event the loss is 2.4 ms a station on six threads, or 24 s over
10,000 stations. Processes cut it to 0.8 ms.

**Against the server.** The costliest `hf_sim` job in the unified validation is 2013p613797
(Mw 6.6). It took 1,138 s on 4 Cascade cores. Its domain holds 49,318 stations of the workflow's site
table, which makes 92 core-ms a station. A plane of the same size and magnitude with made-up
slip, at a sample of those stations, takes 78 core-ms here in Rust and 43 in numpy. That job
should take a little over half as long. Nothing has been timed on Cascade itself.

**CyberShake.** All 910 realisations in `cs_nshm_2022` (555 ruptures, 58.5 million station
records at dt 0.01 s) were timed from their own stoch files, two random points of the domain
each, with all six cores busy:

| | median | 90th percentile | largest |
|---|---|---|---|
| sources | 1,585 | 5,178 | 6,985 |
| core-seconds a station | 0.17 | 0.64 | 0.95 |
| core-hours a realisation | 3.0 | 15 | 24 |

That is 5,100 core-hours for the campaign. Rust took 5 to 18 times as long on 11 of the same
realisations, with a median of 7.

**A core here is about a Cascade core.** On 36 events of `cybershake_distributed_seismicity`,
the Rust jobs' measured core-time was 1.04 times what Rust's speed here predicts. Those jobs
took 58 core-hours, and numpy takes 14.5 here on the same inputs. The smallest events, with
four sources, cost numpy up to four times more: 204 core-seconds against 53.

numpy itself has not been run on Cascade. It leans on memory bandwidth more than Rust does:
one station of a large rupture takes 0.15 s alone, and 0.25 core-seconds with all six cores
busy. So time one job on a full node first.

**So there is no Rust.** There is no compiler, no wheels per platform and no second language
to read. `hf-sim` must hold BLAS to one thread per worker, or the workers compete for cores.
A worker needs up to 0.35 GB for the largest rupture.

## Target layout

    hf_simulation/
      sources.py     Sources, corner frequencies, planes to sources
      medium.py      Layers, geodesic, trace, site_gain
      radiation.py   moment tensors and the conical average
      duration.py    PathDuration and the published tables
      synthesis.py   window, low_rank, modulated_noise
      simulate.py    simulate, station seeds
    tests/

Budget: 550 lines of Python, and tests no larger.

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
3. **Make it fast.** Done in the reference, by the synthesis above, with no kernel.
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
