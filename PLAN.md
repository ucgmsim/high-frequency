# Replacing the port

This package was a Rust port of EMOD3D's `hb_high`: 6,350 lines of Rust, 630 of bindings and
900 of Python. It is now about 1,000 lines of Python, more than half of them docstrings.
`PHYSICS.md` explains the method. This page records the evidence for the change and what is
left to do. Delete it once the workflow has switched, and move the
table of evidence to `PHYSICS.md` first.

## Left to do

1. **Switch the workflow.** `hf_sim.py` calls the old interface. It should build one `Sources`
   table from the stoch file, draw `scatter_rupture_speed` once for the event, and call
   `simulate` for each station, with BLAS held to one thread per worker. The `rayset` and
   `fmax_hz` settings go. Production's `c0` is 2.1.
2. **Validate.** Run the last release and this over the validation events, and compare
   residuals and the correlation between stations. Gate: within 2%, apart from the changes
   decided below.
3. **Time one job on a full Cascade node.** Nothing here has run there.
4. **Release**, once 1 to 3 are done. The workflow's end-to-end tests install this
   repository's `master`, so merge this together with the workflow's switch.

#6, #20 and #77 describe code that is gone, as does PR #61. #32 is fixed, since `simulate`
rounds the sample count, so PR #64 is only needed for another release of the port.

## Evidence that it is enough

Both codes were run on the same inputs, and compared by mean log intensity
measures: PGA, PGV, Arias, Ds5-95, FAS bands to 40 Hz, and pSA from 0.05 to 2 s. Commit
45b791e holds both, with the script, `reference/compare.py`.

| case | seeds | FAS above 1 Hz, largest difference | PGA, largest |
|---|---|---|---|
| Mw 5.0, 20 km | 1000 | 1.2% | 0.8% |
| Mw 6.5, 40 km | 600 | 1.9% | 0.7% |
| Mw 6.5, above the fault | 400 | 1.5% | 0.6% |
| two planes, 180 km | 600 | 1.1% | 1.4% |
| Alpine, 2,827 sources | 24 | 3.2% (noise 1.1%) | 7.0% (noise 3.5%) |

Two small differences are probably real. Ds5-95 is 0.2-1.9% shorter in every case, and the
two-plane case is 3-5% higher at 0.1-0.2 Hz, far below where the low frequencies take over.

Not tested: correlation between frequencies or stations, `vs_moho` truncation, and a real
multi-segment rupture.

`plane_centres` follows a geodesic along strike, where the port scaled degrees by a constant.
Cells agree to 31 m on planes up to 40 km long, and differ by 3.7 km at the ends of a single
411 km plane.

## What each generalisation replaced

| Before | Now | Why it is the same model |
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
| Rupture-velocity bands and overrides per segment | `rupture_speed_fraction` and `scatter_rupture_speed` per source | The taper is one `np.interp` over depth |
| Five numbered duration models | A `PathDuration` table | They were all piecewise linear |

## What went, with nothing in its place

- `fmax_hz`: ignored whenever kappa is positive (#20).
- Straight rays and Moho reflections: nobody uses them, and the reflection's vertical cone
  is wrong (#77). A reflection could return as another row of leg
  lengths in `_trace`.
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
(Mw 6.6). It took 1,138 s on 4 Cascade cores. Its domain holds 49,318 stations of the
workflow's site table, which makes 92 core-ms a station. A plane of the same size and
magnitude with made-up slip, at a sample of those stations, takes 78 core-ms here in Rust
and 43 in numpy. That job should take a little over half as long. Nothing has been timed on
Cascade itself.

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

## Decided, 25 December 2026

- **Duration past 270 km** follows Boore & Thompson (2014) as published, 0.156 s/km.
  Production repeated the last slope, 0.177.
- **Rupture-speed scatter** is drawn once per event, by whoever makes the sources, instead
  of once per station. One station's statistics hold, but stations become correlated.
- **Geometry** stays on WGS84 geodesics, with longitude, latitude and true bearings, from
  `pyproj.Geod`. A projected CRS is not part of this work.
- **Rays** other than the direct one are removed, and `fmax_hz` with them. The workflow's
  `rayset` and `fmax_hz` settings go when it switches.
