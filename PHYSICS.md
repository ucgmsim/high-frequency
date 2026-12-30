# The physics

What the code computes, and why it takes the form it does. The equations are from Boore
(1983) and Graves & Pitarka (2010, 2015), "G&P" below. Section 7 lists where the code
departs from them.

## 1. The idea

High-frequency ground motion looks like filtered noise. So the stochastic method does not
solve the wave equation. It takes the Fourier amplitude spectrum from seismology, as a
product of source, path and site, and gives it a random phase (Boore 1983). A different seed
gives another, equally plausible, record.

G&P extend this to a finite fault. Divide the fault into point sources, give each its own
spectrum, duration and arrival time, and add them up. The acceleration spectrum of source i
at one station is

    A_i(f) = 2 R_i / (4 pi rho beta^3 r)            radiation, free surface, spreading
             * M_i (2 pi f)^2 / (1 + (f / f_i)^2)   source
             * exp(-pi f^(1-x) t*)                  path
             * G(f) exp(-pi kappa f)                site

with `rho` and `beta` the density and shear-wave speed at the source, and `r` the length of the
ray.

## 2. Source (`sources.py`)

**One Brune spectrum.** G&P (2010) eq. 12 multiplies a subfault's Brune spectrum by Frankel's
factor, which brings the subfault's corner down to the mainshock's:

    S(f) = m F f^2 / (1 + F (f / f_c)^2)

That is again a Brune spectrum, with moment `F m` and corner `f_c / sqrt(F)`, so the code
works out those two numbers and has no factor. Here `m = stress * dl^3`.

**Why sqrt(N).** The paper defines `F = M0 / (N stress dl^3)`. The production Fortran used
`sqrt(N)`, and so does this. The sources have independent random phases, so they add in power
and not in amplitude. N equal sources then need a level of `M0 / sqrt(N)` each for the sum to
have the whole moment `M0`. The paper's `N` would suit a coherent sum.

**Unequal sources.** The sum over sources stands for an integral over the fault, and
`sqrt(N)` is a quadrature weight for equal areas. For any areas it becomes

    M_i = m_i sqrt(A / a_i)

where source i has moment `m_i` and area `a_i`, and `A` is the total area. Dividing a source
into pieces then leaves the summed spectrum at long periods alone.

**Corner frequency.** From the rupture speed `V` (G&P 2010, eq. 13; 2015, eq. 1):

    f_c = c0 V / (alpha pi dl),    dl = sqrt(a_i)

`alpha` raises the corners of shallow-dipping thrusts. Rupture is slower near the surface and
at depth, which `rupture_speed_fraction` applies. `scatter_rupture_speed` then varies it at
random.

**Stress drop** moves the corner but not the long-period level: the corner goes as
`sqrt(stress)` and the high-frequency level as `stress`. That is not Brune's `stress^(2/3)`,
because here `f_c` comes from the rupture speed. Read it as a control on the strength of
high-frequency radiation, as Boore (1983) advises.

## 3. Path (`medium.py`, `duration.py`)

`simulate` asks a `Medium` for the speed and density at each source, the ray and the site gain.
This section and the next describe `Layers`, the 1-D one. The path duration uses the straight
distance to the source, whatever the medium.

**Ray.** The direct shear wave through flat layers. By Snell's law one number fixes the ray,
and `_trace` solves for the one that reaches the station. That number is the tangent of the ray's
angle in the fastest layer it crosses. The range is an increasing, concave function of it, so
Newton's method converges from the left without a bracket.

**Attenuation.** `t*` is the travel time in each layer over its `Q0`, summed. With
`Q(f) = Q0 f^x`, the loss is `exp(-pi f^(1-x) t*)`.

**Duration.** A source shakes the station for `1 / f_i` plus a path term that grows with
distance. The path term is a piecewise-linear table. Its slope past the last knot is part of
the table. The noise window is 2.12 times as long as that, so that it can decay (Boore 1983
makes it about twice as long).

## 4. Site (`medium.py`)

**Gain** is the quarter-wavelength method (Boore & Joyner 1997). A wave of frequency f feels
the material that a shear wave crosses in a quarter period. The gain is the square root of
the impedance at the source over the average impedance of that material.

**Kappa** is the loss in the last few hundred metres, `exp(-pi kappa f)` (Anderson & Hough
1984).

## 5. Radiation (`radiation.py`)

A double couple radiates in lobes. The real pattern at high frequency is blurred, so G&P
(2010, eq. 11) average it over 45 degrees either side in strike, dip, rake, azimuth and
take-off. The original code did that with thousands of random draws per source.

The coefficient is linear in the moment tensor, `R = p . T`, where `p` depends only on
direction and `T` only on mechanism. So the mean square is

    <R^2> = sum_ij <p_i p_j> <T_i T_j>

and each average is a short quadrature. There is nothing random left in it. The vertical
follows the production code: half the mean of `|SV sin(takeoff)|`, over all azimuths and the
upgoing part of a 40 degree cone.

## 6. From spectra to a record (`synthesis.py`, `simulation.py`)

Boore's recipe for one source: draw white noise, multiply it by a window, transform, multiply
by the spectrum, and transform back. The window is the Saragoni & Hart (1974) envelope, with
unit energy.

Done source by source, that takes a transform for each of them. But windowed, filtered
Gaussian noise is a Gaussian process, and so is the sum of any number of them. A Gaussian
process is known by its covariance alone. So the code draws the sum directly:

1. The spectra differ only in corner, `t*` and site gain. An SVD writes them all as mixtures of 5
   to 14 shared spectra, `A_i(f) = sum_k c_ik B_k(f)`.
2. The noise into the `B_k` is white in time, with covariance between them of
   `C(t) = sum_i R_i^2 w_i(t)^2 c_i c_i^T`, where `w_i` is source i's window.
3. Draw that noise with the square root of `C(t)`, filter each part by its `B_k`, and add.

The cost is one transform per shared spectrum, whatever the number of sources.
`TOLERANCE` and `WINDOW_STEPS` set the accuracy: about 0.2% in the spectra, and 0.6% in the
power at any time, wherever that is above a tenth of its peak.

The three components have independent noise, as in the original.

## 7. Departures from the papers

The README compares this package with the SCEC Broadband Platform's `hb_high`.

- **The window's length.** G&P (2010, eq. 17) and the Broadband Platform make it the duration
  itself. The factor of 2.12 comes from New Zealand's build of `hb_high`. It lowers the peaks,
  because the energy of a window is fixed.
- **sqrt(N)** in place of N, for the reason in section 2.
- **The defaults** for the weak zones. The README's table has them beside the published values.
- **The vertical component** follows the production code, which averages it differently from
  the horizontals (section 5).

## 8. Ground in three dimensions (`grid.py`)

`GridMedium` replaces the flat layers of sections 3 and 4 with values on a grid, linear
between its points. The caller makes the grid. Depths are below the ground, so the ground is
flat.

**Ray.** Fermat's principle: of the paths near it, the ray is the quickest. The code moves a
chain of 80 points until no step makes it quicker. Its time is like the energy of a stretched
string whose tension is the slowness, so each step goes to where that string would rest. The
points crowd towards the station, where the speed changes most. The ray gives the length,
the time, `t*` and the direction at the source, as in section 3.

**Floor.** No ray goes below its source: the values at that depth continue down from it.
Without this floor, the quickest ray from a crustal source to a station past about 100 km
runs along the fast rock at the Moho. That is a head wave. It is weak, but the model would
give it up to twice the amplitude of the direct ray, at 10 Hz and 300 km. `Layers` has the
same floor, because it traces only the direct ray upwards. From 10 to 300 km in the
production layers, no ray is now more than 0.1% earlier than that direct ray, and 99% are
less than 0.3% later.

The slowness gradient stops at the floor, and a ray can stick there. So the code bends a
second ray from a start that runs along the floor, and keeps the quicker.

The floor selects a ray, and is not a limit on where waves go. Where speed grows smoothly
with depth, the true direct ray can dip below its source, and the floored one is a little
late. A source in the sediment of a basin is held there, although the first arrival dives into
the rock below. In a synthetic basin 2 km deep, half the rays from such sources take about
twice as long as the first arrival or more, and a few take over three times. That first
arrival is itself a head wave, along the floor of the basin. An estimate from the spreading of
the rays made it the weaker of the two at stations in the basin, but was not reliable at
stations on rock beside it. Sources below the basin do not have this difference.

**Levels.** Do not read the model at the grid's levels alone. The ground jumps at the floor of
a basin, and the levels miss where. `level_weights` averages finer samples onto the levels,
which keeps the vertical travel time. Average the slowness and `slowness / Q`, because time
and `t*` add those up. This also smooths the jumps, which otherwise stop rays from bending.

These are the errors at the 20% of stations with the sharpest change sideways, for 40 by 40 km
of the New Zealand model at the edge of the Canterbury basin. The columns are 200 m apart. The
reference is the quickest of 24 rays through 50 m columns.

| Levels | Time, 95% within | `t*`, 95% within | Direction, 95% within |
|---|---|---|---|
| 151, every 200 m, read at the level | 2.2% | 9.4% | 7.6 degrees |
| 54, 50 m apart at the surface, read at the level | 1.5% | 5.0% | 7.4 degrees |
| 36, 50 m apart at the surface, averaged | 0.6% | 2.1% | 5.3 degrees |

Columns 100 m apart gain nothing, because by then most of the error is in the bending.

**Site gain.** As in section 4, down a `Column` of the station's own.

**The limit.** Bending finds the quickest path near the arc it starts from, and that is not
always the quickest of all. The arc sags by a fifth of the range, because a straight start
stays in slow ground. The numbers here and in the table are from before the floor. In real basins this costs little. At five of the sharpest stations of
the block above, against the first arrivals of an eikonal solver, half the rays are less than
0.5% late and 99% less than 2.1%. It costs more beside a cliff. In a basin 2 km deep with a
wall straight down and rock four times as fast, half the rays to a station 200 m inside the
wall are over 17% late. The first arrival there climbs the rock and turns in at the last
moment, but the code finds the ray through the basin. The effect fades within about 2 km of
the wall. `tests/test_grid.py` holds the code to both.

## References

- Anderson & Hough (1984). A model for the shape of the Fourier amplitude spectrum of
  acceleration at high frequencies. *BSSA* 74.
- Boore (1983). Stochastic simulation of high-frequency ground motions based on seismological
  models of the radiated spectra. *BSSA* 73. Start here: the first eleven equations are section 6.
- Boore & Joyner (1997). Site amplifications for generic rock sites. *BSSA* 87.
- Boore & Thompson (2014). Path durations for use in the stochastic-method simulation of
  ground motions. *BSSA* 104.
- Boore & Thompson (2015). Revisions to some parameters used in stochastic-method simulations
  of ground motion. *BSSA* 105.
- Graves & Pitarka (2010). Broadband ground-motion simulation using a hybrid approach. *BSSA*
  100. Equations 10 to 17.
- Graves & Pitarka (2015). Refinements to the Graves and Pitarka (2010) broadband
  ground-motion simulation method. *SRL* 86.
- Saragoni & Hart (1974). Simulation of artificial earthquakes. *EESD* 2.
