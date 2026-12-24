"""Compare `simulation.simulate` with the Rust simulator: IM means over seeds, same inputs.

uv run --no-sync python reference/compare.py CASE N_SEEDS
"""

# ruff: noqa: ANN001, D101, D103
import dataclasses
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyproj

import hf_simulation as rust
from hf_simulation import duration, medium, simulation, sources

FIXTURES = Path(__file__).parents[1] / "harness" / "fixtures"
GEOD = pyproj.Geod(ellps="WGS84")
KAPPA, Q_EXPONENT, SIGMA = 0.045, 0.6, 0.1
BANDS = [(0.1, 0.2), (0.2, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 40)]
# The Rust table repeats its last slope past 270 km instead of the paper's 0.156.
DURATION = dataclasses.replace(duration.BOORE_THOMPSON_2014, tail_s_km=16.8 / 95.0)


@dataclasses.dataclass
class Plane:
    lon: float
    lat: float
    strike: float
    dip: float
    rake: float
    top: float
    dx: float
    dy: float
    dhypo: float
    moment: np.ndarray
    rupture_time: np.ndarray


def read_layers():
    rows = np.loadtxt(FIXTURES / "velocity_model", skiprows=1)
    thickness, vp, vs, rho, qp, qs = rows.T.copy()
    f32 = np.float32
    return medium.Layers(thickness, vs, rho, qs), rust.VelocityModel1D(
        thickness_km=thickness.astype(f32),
        vp_km_s=vp,
        vsh_km_s=vs,
        density_g_cm3=rho,
        quality_factor_p=qp.astype(f32),
        quality_factor_s=qs.astype(f32),
        vs_moho_km_s=999.9,
    )


def read_alpine():
    text = (FIXTURES / "stoch" / "alpine_base_r1.stoch").read_text().split()
    lon, lat, nx, ny, dx, dy = text[1:7]
    strike, dip, rake, top, _shypo, dhypo = map(float, text[7:13])
    nx, ny, dx, dy = int(nx), int(ny), float(dx), float(dy)
    slip, _rise, onset = np.array(text[13:], float).reshape(3, ny, nx)
    moment = 3.0e10 * slip * 0.01 * dx * dy * 1e6
    return [
        Plane(
            float(lon), float(lat), strike, dip, rake, top, dx, dy, dhypo, moment, onset
        )
    ]


def synthetic(magnitude, nx, ny, dx, dip, rake, top, seed, lon=172.0):
    rng = np.random.default_rng(seed)
    weight = rng.gamma(1.5, size=(ny, nx))
    moment = 10 ** (1.5 * magnitude + 9.05) * weight / weight.sum()
    j, i = np.mgrid[:ny, :nx]
    onset = np.hypot((i - nx / 3) * dx, (j - ny / 2) * dx) / 2.8
    return Plane(lon, -43.5, 40.0, dip, rake, top, dx, dx, ny * dx / 2, moment, onset)


def centres(plane):
    """Geodetic subfault centres, placed the way the Rust code does."""
    ny, nx = plane.moment.shape
    j, i = np.mgrid[:ny, :nx]
    along, down = (i + 0.5 - nx / 2) * plane.dx, (j + 0.5) * plane.dy
    strike, dip = np.radians([plane.strike, plane.dip])
    east = along * np.sin(strike) + down * np.cos(dip) * np.cos(strike)
    north = along * np.cos(strike) - down * np.cos(dip) * np.sin(strike)
    per_east = GEOD.inv(0, plane.lat, 1, plane.lat)[2] / 1000
    per_north = GEOD.inv(0, plane.lat, 0, plane.lat + 1)[2] / 1000
    return (
        plane.lon + east / per_east,
        plane.lat + north / per_north,
        plane.top + down * np.sin(dip),
    )


def to_sources(planes, rng, stress):
    """The numpy inputs."""
    rows = []
    hypocentre = max(p.top + p.dhypo * np.sin(np.radians(p.dip)) for p in planes)
    deep = max(15.0, hypocentre)
    for p in planes:
        lon, lat, depth = (x.ravel() for x in centres(p))
        factor = 0.8 * np.interp(
            depth, [5.0, 8.0, deep, deep + 5.0], [0.6, 1.0, 1.0, 0.6]
        )
        factor = np.minimum(
            factor * np.exp(SIGMA * rng.standard_normal(depth.size)), 1.4
        )
        one = np.ones(depth.size)
        rows.append(
            (
                lon,
                lat,
                depth,
                p.dx * p.dy * one,
                p.strike * one,
                p.dip * one,
                p.rake * one,
                p.moment.ravel(),
                p.rupture_time.ravel(),
                factor,
                stress * one,
            )
        )
    return sources.Sources(*map(np.concatenate, zip(*rows, strict=True)))


def to_slip_model(planes, stress):
    f32 = np.float32
    return rust.SlipModel(
        [
            rust.FaultSegment(
                longitude_deg=p.lon,
                latitude_deg=p.lat,
                strike_deg=p.strike,
                dip_deg=p.dip,
                rake_deg=p.rake,
                top_depth_km=p.top,
                subfault_length_km=p.dx,
                subfault_width_km=p.dy,
                hypocentre_along_strike_km=0.0,
                hypocentre_down_dip_km=p.dhypo,
                moment_n_m=p.moment.astype(f32),
                rise_time_s=np.zeros(p.moment.shape, f32),
                rupture_time_s=p.rupture_time.astype(f32),
                stress_drop_bars=np.full(p.moment.shape, stress, f32),
            )
            for p in planes
        ]
    )


def measures(record, dt):
    """Log IMs of (component, time): PGA, PGV, Arias, Ds5-95, FAS bands, pSA."""
    n = 2 * record.shape[-1]
    frequency = np.fft.rfftfreq(n, dt)
    spectrum = np.fft.rfft(record, n)
    omega = 2 * np.pi * frequency
    velocity = np.fft.irfft(spectrum / np.where(omega > 0, 1j * omega, np.inf), n)[
        ..., : n // 2
    ]
    energy = np.cumsum(record**2, -1)
    out = {
        "PGA": np.abs(record).max(-1),
        "PGV": np.abs(velocity).max(-1),
        "AI": energy[..., -1] * dt,
    }
    out["Ds595"] = np.array(
        [
            np.diff(np.searchsorted(e, [0.05 * e[-1], 0.95 * e[-1]]))[0] * dt
            for e in energy
        ]
    )
    for low, high in BANDS:
        if high <= 0.5 / dt:
            band = (frequency >= low) & (frequency < high)
            out[f"FAS {low}-{high}"] = dt * np.sqrt(
                (np.abs(spectrum[..., band]) ** 2).mean(-1)
            )
    for period in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        w = 2 * np.pi / period
        response = -1 / (w**2 - omega**2 + 0.1j * w * omega)
        out[f"pSA {period}"] = w**2 * np.abs(
            np.fft.irfft(spectrum * response, n)[..., : n // 2]
        ).max(-1)
    return np.log(np.stack(list(out.values()))), list(out)


def numpy_run(job):
    planes, layers, station, length, dt, stress, seed = job
    rng = np.random.default_rng(seed)
    rupture = to_sources(planes, rng, stress)
    site = medium.Station(*station, KAPPA, Q_EXPONENT)
    return measures(
        simulation.simulate(
            rupture,
            layers,
            site,
            DURATION,
            duration_s=length,
            dt_s=dt,
            rng=rng,
            c0=2.1,
        ),
        dt,
    )[0]


def compare(name, planes, station, length, dt, n_seeds, stress=50.0):
    layers, rust_layers = read_layers()
    simulator = rust.Simulator(
        to_slip_model(planes, stress),
        rust_layers,
        rust.HfConfig(
            record=rust.RecordParameters(duration_s=length, dt=dt),
            source=rust.SourceParameters(corner_frequency_constant=2.1),
            path=rust.PathParameters(
                path_duration_model=rust.PathDurationModel.BOORE_THOMPSON_2014
            ),
        ),
    )
    full = np.full(n_seeds, 1.0, np.float32)
    began = time.perf_counter()
    records = simulator.run_stations(
        latitude_deg=station[1] * full,
        longitude_deg=station[0] * full,
        station_seed=np.arange(n_seeds, dtype=np.uint64) + 1,
        kappa_s=KAPPA * full,
        q_frequency_exponent=Q_EXPONENT * full,
    )
    rust_s = (time.perf_counter() - began) / n_seeds
    old = np.stack([measures(r.astype(float), dt)[0] for r in records.swapaxes(0, 1)])
    began = time.perf_counter()
    jobs = [(planes, layers, station, length, dt, stress, s) for s in range(n_seeds)]
    numpy_run(jobs[0])
    one_s = time.perf_counter() - began
    with ProcessPoolExecutor(2) as pool:
        new = np.stack(list(pool.map(numpy_run, jobs)))
    names = measures(records[:, 0].astype(float), dt)[1]
    ratio = new.mean(0) - old.mean(0)
    error = np.sqrt((new.var(0, ddof=1) + old.var(0, ddof=1)) / n_seeds)
    spread = new.std(0) / old.std(0)
    print(
        f"\n{name}: {sum(p.moment.size for p in planes)} sources, {length:g} s, dt {dt:g}, "
        f"{n_seeds} seeds; s/station rust {rust_s:.3f}, numpy {one_s:.2f}"
    )
    print(
        f"{'':>12}"
        + "".join(
            f"{c + ' ln(numpy/rust)':>26}{'sd':>6}" for c in simulation.COMPONENTS
        )
    )
    for k, im in enumerate(names):
        print(
            f"{im:>12}"
            + "".join(
                f"{ratio[k, c]:>+18.3f} ± {error[k, c]:.3f}{spread[k, c]:>6.2f}"
                for c in range(3)
            )
        )


def cases():
    small = [synthetic(5.0, 3, 3, 1.0, 60, 90, 4.0, 1)]
    crustal = [synthetic(6.5, 14, 9, 2.0, 50, 120, 1.0, 2)]
    pair = [
        synthetic(6.8, 20, 8, 2.0, 80, 180, 0.0, 3),
        synthetic(6.3, 8, 6, 2.0, 35, 90, 6.0, 4, lon=172.5),
    ]
    return {
        "small": ("Mw 5.0 thrust, 20 km", small, (172.2, -43.4), 60.0, 0.01),
        "crustal": ("Mw 6.5 oblique, 40 km", crustal, (172.4, -43.3), 80.0, 0.01),
        "above": (
            "Mw 6.5 oblique, above the fault",
            crustal,
            (172.05, -43.52),
            60.0,
            0.005,
        ),
        "pair": ("two planes, 180 km", pair, (174.0, -42.6), 200.0, 0.01),
        "alpine": ("Alpine, 257 x 11", read_alpine(), (172.63, -43.53), 300.0, 0.01),
    }


if __name__ == "__main__":
    compare(*cases()[sys.argv[1]], int(sys.argv[2]))
