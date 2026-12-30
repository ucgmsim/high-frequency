"""Draw the README's section of rays through the edge of the Canterbury basin.

The ground is NZCVM as `hf-sim` samples it, so this runs in the environment of
https://github.com/ucgmsim/workflow, with a copy of the model's data. It takes a few
seconds::

    uv run --with matplotlib python docs/rays.py NZCVM_DATA_DIRECTORY docs/images
"""

import dataclasses
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyproj
from matplotlib.patches import Rectangle
from style import LINES, VIRIDIS, bands, bar

import hf_simulation as hf
from workflow import defaults
from workflow.crs import transformers
from workflow.nzcvm_medium import sample_medium
from workflow.realisations import NZCVMSettings

NZTM = pyproj.CRS(2193)
_, TO_WGS84 = transformers(NZTM)
NORTH_KM = 5220.0
WEST_KM, EAST_KM = 1528.0, 1592.0
STATION_KM = 1566.0
SOURCE_DEPTH_KM = 12.0
SOURCES_KM = np.arange(1532.0, 1591.0, 4.0)
ONE_SOURCE_KM = 1540.0
DEPTH_KM = 16.0  # of the section drawn
CLOSE_KM = (1551.0, 1575.0, 2.4)  # the part drawn larger: west, east and depth
KAPPA_S, Q_EXPONENT = 0.045, 0.6
FREQUENCY_HZ = 10.0


def places(east_km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longitudes and latitudes along the section."""
    return TO_WGS84.transform(
        1000.0 * east_km, np.full(east_km.shape, 1000.0 * NORTH_KM)
    )


def sources_at(east_km: np.ndarray) -> hf.Sources:
    """Point sources along the section, at one depth."""
    longitude, latitude = places(east_km)
    return hf.Sources(
        longitude_deg=longitude,
        latitude_deg=latitude,
        depth_km=SOURCE_DEPTH_KM,
        area_km2=4.0,
        strike_deg=0.0,
        dip_deg=60.0,
        rake_deg=90.0,
        moment_n_m=1e17,
        rupture_time_s=0.0,
        rupture_speed_fraction=0.8,
        stress_drop_bars=50.0,
    )


def station_at(east_km: float) -> hf.Station:
    """A station on the section."""
    longitude, latitude = places(np.array([east_km]))
    return hf.Station(float(longitude[0]), float(latitude[0]), KAPPA_S, Q_EXPONENT)


def paths(
    medium: hf.GridMedium, station: hf.Station, sources: hf.Sources
) -> np.ndarray:
    """The nodes of each ray, (axis, source, node), in kilometres of the CRS."""
    starts = medium._points(
        sources.longitude_deg, sources.latitude_deg, sources.depth_km
    )
    end = medium._points(station.longitude_deg, station.latitude_deg, 0.0)
    rays = medium._bend(starts.astype(np.float32), end.astype(np.float32), (0, 0))
    return rays + np.append(medium.corner_km, 0.0)[:, None, None]


def main(data: str, output: str) -> None:
    """Sample the ground and draw the figure.

    Parameters
    ----------
    data : str
        Directory of the NZCVM release.
    output : str
        Directory to write to.
    """
    text = json.dumps(
        defaults.load_defaults(defaults.DefaultsVersion.v26_7_1Hz)["nzcvm"]
    )
    settings = NZCVMSettings.from_dict(
        json.loads(text.replace('"/nzcvm/', f'"{Path(data).resolve()}/'))
    )
    stations_km = np.arange(1546.0, 1586.1, 0.5)
    sources, one = sources_at(SOURCES_KM), sources_at(np.array([ONE_SOURCE_KM]))
    # The grid stops just below its deepest source, so ask for all the depth that is drawn.
    deep = dataclasses.replace(sources, depth_km=DEPTH_KM)
    medium = sample_medium(settings, NZTM, deep, *places(stations_km), num_threads=6)
    one_dimensional = hf.Layers(
        **{
            name: np.array(column)
            for name, column in json.loads(
                (Path(__file__).parents[1] / "tests/data/ruptures.json").read_text()
            )["layers"].items()
        }
    )

    station = station_at(STATION_KM)
    rays = paths(medium, station, sources)
    print("rays leave the section by at most (km)", np.abs(rays[1] - NORTH_KM).max())
    east = medium.corner_km[0] + medium.step_km * np.arange(
        medium.slowness_s_km.shape[0]
    )
    row = round((NORTH_KM - medium.corner_km[1]) / medium.step_km)
    down = np.arange(0.0, DEPTH_KM, 0.02) + 0.01
    speed = 1.0 / np.stack(
        [np.interp(down, medium.depth_km, s) for s in medium.slowness_s_km[:, row]], 1
    )

    scale = bands([0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.25, 3.5, 3.75], VIRIDIS)
    figure = plt.figure(figsize=(11.0, 10.2))
    whole = figure.add_axes((0.07, 0.695, 0.90, 0.255))
    close = figure.add_axes((0.07, 0.385, 0.90, 0.225))
    loss = figure.add_axes((0.07, 0.06, 0.90, 0.20))
    edges = np.append(east, east[-1] + medium.step_km) - medium.step_km / 2
    for axes in (whole, close):
        axes.pcolormesh(
            edges, np.append(0.0, down + 0.01), speed, cmap=scale.cmap, norm=scale.norm
        )
        axes.plot(rays[0].T, rays[2].T, color="black", lw=0.9)
        axes.plot(
            STATION_KM,
            0.0,
            "v",
            color="white",
            mec="black",
            ms=12,
            clip_on=False,
            zorder=5,
        )
        axes.set_ylabel("Depth (km)")
    whole.plot(
        SOURCES_KM,
        np.full(SOURCES_KM.shape, SOURCE_DEPTH_KM),
        "*",
        color="white",
        mec="black",
        ms=12,
    )
    whole.set(xlim=(WEST_KM, EAST_KM), ylim=(DEPTH_KM, 0.0))
    whole.set_title("Rays from 12 km down to a station in the basin", pad=12)
    left, right, bottom = CLOSE_KM
    whole.add_patch(Rectangle((left, 0.0), right - left, bottom, fill=False, lw=1.2))
    close.set(xlim=(left, right), ylim=(bottom, 0.0))
    close.set_title("The box, with depth stretched", pad=12)
    bar(
        scale,
        figure.add_axes((0.22, 0.315, 0.60, 0.012)),
        "Shear-wave speed (km/s)",
    )

    for name, ground, colour, up in (
        ("NZCVM", medium, LINES[0], -7),
        ("1-D model", one_dimensional, LINES[1], 7),
    ):
        t_star = np.array(
            [ground.trace(one, station_at(place)).t_star_s[0] for place in stations_km]
        )
        kept = np.exp(-np.pi * FREQUENCY_HZ ** (1.0 - Q_EXPONENT) * t_star)
        loss.plot(stations_km, kept, color=colour, lw=1.6)
        loss.annotate(
            name, (stations_km[-1], kept[-1]), (6, up), textcoords="offset points",
            va="center", color=colour,
        )  # fmt: skip
    loss.set(
        xlim=(WEST_KM, EAST_KM), xlabel="Easting (km, NZTM)", ylabel="Amplitude kept"
    )
    loss.set_ylim(bottom=0.0)
    loss.set_title(
        f"Share of 10 Hz motion that survives the path from the source at {ONE_SOURCE_KM:.0f} km"
    )
    figure.savefig(Path(output) / "basin_rays.png")


if __name__ == "__main__":
    main(*sys.argv[1:3])
