"""Draw the README's check that one draw has the statistics of a sum over sources.

The SCEC Broadband Platform's `hb_high` makes noise for each source, multiplies it by the
source's window, transforms it, multiplies it by the source's spectrum, and adds the
sources up. `summed` does the same. `simulate` draws the sum. The rupture is GeoNet event
2013p613797 of `tests/data`, in 112 sources. It takes about a minute::

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=tests uv run --extra test --with matplotlib \\
        python docs/one_draw.py docs/images
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from style import LINES

import hf_simulation as hf
from ground import NEW_ZEALAND, real_rupture
from hf_simulation import simulation, synthesis
from hf_simulation.medium import _geodesic
from hf_simulation.radiation import _radiation
from hf_simulation.simulation import KM
from hf_simulation.sources import _brune

STATION = hf.Station(174.6, -41.45, kappa_s=0.045, q_exponent=0.6)
DURATION_S, DT_S = 40.0, 0.01
C0, C_ALPHA = 2.1, 0.1
SEEDS = 300
SMOOTH_S = 0.5


def summed(sources: hf.Sources, rng: np.random.Generator) -> np.ndarray:
    """The record as a sum over sources, each with noise of its own."""
    speed, density = NEW_ZEALAND.properties_at(sources)
    rays = NEW_ZEALAND.trace(sources, STATION)
    moment, corner = _brune(sources, speed, C0, C_ALPHA)
    spreading = 4.0 * np.pi * density * (speed * KM) ** 3 * rays.length_km * KM
    amplitude = _radiation(sources, rays.azimuth_rad, rays.takeoff_rad)
    amplitude *= (simulation.FREE_SURFACE * moment / spreading)[:, None]
    slant = np.hypot(_geodesic(sources, STATION)[0], sources.depth_km)
    length = simulation.WINDOW_FACTOR * (1.0 / corner + hf.BOORE_THOMPSON_2014(slant))
    start = sources.rupture_time_s + rays.time_s - synthesis.PEAK * length

    # Long enough that nothing wraps round: every window starts after the origin time.
    n = 2 * round(DURATION_S / DT_S)
    time = np.arange(n) * DT_S
    frequency = np.fft.rfftfreq(n, DT_S)[1:]
    spectra = simulation._spectra(
        sources, NEW_ZEALAND, STATION, corner, rays.t_star_s, frequency
    )
    total = np.zeros((3, n // 2 + 1), complex)
    for i in range(len(length)):
        window = synthesis._window(time[:, None] - start[i], length[i : i + 1])[:, 0]
        noise = np.fft.rfft(window * rng.standard_normal((3, n)))
        total[:, 1:] += amplitude[i, :, None] * noise[:, 1:] * spectra[i]
    total[:, 1:] *= (2.0 * np.pi * frequency) ** 2
    total[:, 1:] *= np.exp(-np.pi * STATION.kappa_s * frequency)
    return (np.fft.irfft(total, n) / np.sqrt(DT_S))[:, : n // 2]


def drawn(sources: hf.Sources, rng: np.random.Generator) -> np.ndarray:
    """The record as `simulate` makes it."""
    return hf.simulate(
        sources,
        NEW_ZEALAND,
        STATION,
        hf.BOORE_THOMPSON_2014,
        duration_s=DURATION_S,
        dt_s=DT_S,
        rng=rng,
        c0=C0,
        c_alpha=C_ALPHA,
    )


def main(output: str) -> None:
    """Make many records both ways, and draw one of each and the means.

    Parameters
    ----------
    output : str
        Directory to write to.
    """
    sources = real_rupture("2013p613797")
    methods = {"Sum over sources": summed, "One draw": drawn}
    east = {
        name: np.stack(
            [make(sources, np.random.default_rng((i, s)))[0] for s in range(SEEDS)]
        )
        for i, (name, make) in enumerate(methods.items())
    }
    time = np.arange(round(DURATION_S / DT_S)) * DT_S
    frequency = np.fft.rfftfreq(time.size, DT_S)
    high = 1.1 * max(np.abs(records[0]).max() for records in east.values())

    figure, axes = plt.subplots(2, 2, figsize=(11.0, 6.8), layout="constrained")
    wide = round(SMOOTH_S / DT_S)
    edges = np.geomspace(0.2, 45.0, 45)
    centre = np.sqrt(edges[1:] * edges[:-1])
    which = np.digitize(frequency, edges)
    levels, envelopes = [], []
    for i, (name, records) in enumerate(east.items()):
        axes[0, i].plot(time, records[0], color=LINES[i], lw=0.5)
        axes[0, i].set(xlim=(0, DURATION_S), ylim=(-high, high), xlabel="Time (s)")
        axes[0, i].set_title(f"{name}: one record")
        power = (np.abs(DT_S * np.fft.rfft(records)) ** 2).mean(axis=0)
        level = np.sqrt([power[which == k].mean() for k in range(1, edges.size)])
        mean = (records**2).mean(axis=0).reshape(-1, wide).mean(axis=1)
        levels.append(level)
        envelopes.append(np.sqrt(mean))
        style = {"color": LINES[i], "lw": 3.2 if i == 0 else 1.3, "label": name}
        axes[1, 0].loglog(centre, level, **style)
        axes[1, 1].plot(time[::wide] + SMOOTH_S / 2, np.sqrt(mean), **style)
    axes[0, 0].set_ylabel("Acceleration (cm/s²)")
    axes[1, 0].set(xlabel="Frequency (Hz)", ylabel="Fourier amplitude (cm/s)")
    axes[1, 0].set_title(f"Root-mean-square spectrum of {SEEDS} records")
    axes[1, 1].set(xlim=(0, DURATION_S), ylim=(0, None), xlabel="Time (s)")
    axes[1, 1].set_ylabel("Acceleration (cm/s²)")
    axes[1, 1].set_title(f"Root-mean-square motion of {SEEDS} records")
    axes[1, 0].legend(frameon=False, loc="lower center")
    figure.savefig(Path(output) / "one_draw.png")

    ratio = levels[1] / levels[0] - 1.0
    print(f"spectra differ by {100 * np.sqrt((ratio**2).mean()):.1f}% (RMS over bands)")
    above = envelopes[1] / envelopes[0]
    strong = envelopes[0] > 0.1 * envelopes[0].max()
    print(
        f"envelopes differ by {100 * np.sqrt(((above[strong] - 1) ** 2).mean()):.1f}%"
    )
    totals = [np.sqrt((records**2).mean()) for records in east.values()]
    print(f"overall level differs by {100 * (totals[1] / totals[0] - 1):.2f}%")


if __name__ == "__main__":
    main(sys.argv[1])
