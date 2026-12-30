"""Draw the README's map of shaking, and the animation of it, for an Alpine Fault rupture.

The rupture is `AlpineF2K` of `tests/data`, a CyberShake New Zealand slip model of 1,834
sources. That file has no rupture times, so here the rupture spreads from the fault's
south-west end at a steady speed. The ground is production's 1-D model. A coastline, such
as Natural Earth's (public domain, https://www.naturalearthdata.com), gives the land. It
takes about a minute on six cores::

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=tests uv run --extra test --with matplotlib \\
        --with pyshp --with shapely python docs/shaking.py ne_10m_land.zip docs/images
"""

import dataclasses
import functools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyproj
import shapefile
import shapely
from matplotlib.axes import Axes
from PIL import Image
from style import HEAT, LINES, bands, bar

import hf_simulation as hf
from ground import NEW_ZEALAND, real_rupture, simulate
from hf_simulation.sources import WGS84

CELL_KM = 10.0
BOX_KM = (1070.0, 4740.0, 1730.0, 5520.0)  # west, south, east, north, in EPSG:2193
RUPTURE_SPEED_KM_S = 2.8
DURATION_S, DT_S = 240.0, 0.02
FRAME_S = 2.0  # time between frames, and the length of the mean in each
FPS = 10
GRAVITY = 981.0  # cm/s^2
TOWNS = {
    "Te Anau": (167.72, -45.41),
    "Franz Josef": (170.18, -43.39),
    "Greymouth": (171.21, -42.45),
    "Christchurch": (172.63, -43.53),
}
NZTM = pyproj.Transformer.from_crs(4326, 2193, always_xy=True)


@functools.cache
def rupture() -> hf.Sources:
    """The slip model, with rupture times that grow with distance from one end."""
    still = real_rupture("AlpineF2K")
    longitude, latitude = still.longitude_deg, still.latitude_deg
    first = np.argmin(latitude - 1e-3 * still.depth_km)
    _, _, metres = WGS84.inv(
        np.full_like(longitude, longitude[first]),
        np.full_like(latitude, latitude[first]),
        longitude,
        latitude,
    )
    distance = np.hypot(metres / 1000.0, still.depth_km - still.depth_km[first])
    return dataclasses.replace(still, rupture_time_s=distance / RUPTURE_SPEED_KM_S)


def shake(place: tuple[float, float, int]) -> np.ndarray:
    """The record at a longitude and latitude, in g, for a seed."""
    longitude, latitude, seed = place
    station = hf.Station(longitude, latitude, kappa_s=0.045, q_exponent=0.6)
    settings = {"duration_s": DURATION_S, "dt_s": DT_S, "c0": 2.1}
    return simulate(rupture(), seed, NEW_ZEALAND, station, **settings) / GRAVITY


def summary(place: tuple[float, float, int]) -> tuple[float, np.ndarray]:
    """The peak, and the root-mean-square of each frame, of the horizontals."""
    east, north, _ = shake(place)
    peak = np.sqrt(np.abs(east).max() * np.abs(north).max())
    frames = ((east**2 + north**2) / 2.0).reshape(-1, round(FRAME_S / DT_S))
    return float(peak), np.sqrt(frames.mean(axis=1))


def coastline(path: str) -> shapely.Geometry:
    """The land in the box, in kilometres of EPSG:2193."""
    window = shapely.box(165.0, -48.0, 176.0, -39.0)
    with shapefile.Reader(path) as shapes:
        land = shapely.union_all(
            [
                shapely.make_valid(shapely.geometry.shape(shape)).intersection(window)
                for shape in shapes.iterShapes(bbox=window.bounds)
            ]
        )
    projected = shapely.transform(
        land, lambda p: np.stack(NZTM.transform(p[:, 0], p[:, 1]), 1) / 1000.0
    )
    return projected.intersection(shapely.box(*BOX_KM))


def ground_map(axes: Axes, land: shapely.Geometry) -> None:
    """Set up a map: the coast in black, no ticks and a scale bar."""
    for part in shapely.get_parts(shapely.boundary(land)):
        axes.plot(*shapely.get_coordinates(part).T, color="black", lw=0.6)
    west, south, east, north = BOX_KM
    axes.set(
        xlim=(west, east), ylim=(south, north), aspect="equal", xticks=[], yticks=[]
    )
    axes.plot([east - 130.0, east - 30.0], [south + 30.0] * 2, color="black", lw=2.0)
    axes.text(east - 80.0, south + 40.0, "100 km", ha="center", fontsize=9)


def main(coast: str, output: str) -> None:
    """Simulate every station and draw both figures.

    Parameters
    ----------
    coast : str
        A zipped shapefile of the land.
    output : str
        Directory to write to.
    """
    land = coastline(coast)
    west, south, east, north = BOX_KM
    x = np.arange(west + CELL_KM / 2, east, CELL_KM)
    y = np.arange(south + CELL_KM / 2, north, CELL_KM)
    grid = np.stack(np.meshgrid(x, y), -1)
    on_land = shapely.contains_xy(land, grid[..., 0], grid[..., 1])
    longitude, latitude = NZTM.transform(
        *(1000.0 * grid[on_land].T), direction="INVERSE"
    )
    places = [
        (*p, seed) for seed, p in enumerate(zip(longitude, latitude, strict=True))
    ]
    towns = [(*p, 10_000 + seed) for seed, p in enumerate(TOWNS.values())]
    with ProcessPoolExecutor(6) as pool:
        peaks, frames = zip(*pool.map(summary, places, chunksize=16), strict=True)
        records = list(pool.map(shake, towns))
    print(len(places), "stations")

    sources = rupture()
    fault = np.stack(NZTM.transform(sources.longitude_deg, sources.latitude_deg)) / 1e3
    start = fault[:, np.argmin(sources.rupture_time_s)]
    town_km = np.stack(NZTM.transform(*np.array(list(TOWNS.values())).T), 1) / 1e3
    edges = [
        np.arange(x.size + 1) * CELL_KM + west,
        np.arange(y.size + 1) * CELL_KM + south,
    ]

    # The map, with the records of some towns.
    scale = bands([0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8], HEAT)
    figure = plt.figure(figsize=(12.0, 7.4))
    axes = figure.add_axes((0.01, 0.12, 0.50, 0.84))
    values = np.full(on_land.shape, np.nan)
    values[on_land] = peaks
    axes.pcolormesh(*edges, values, cmap=scale.cmap, norm=scale.norm)
    ground_map(axes, land)
    axes.plot(*fault, ".", color="black", ms=0.8)
    axes.plot(*start, "*", color="white", mec="black", ms=17)
    for name, (e, n) in zip(TOWNS, town_km, strict=True):
        axes.plot(e, n, "s", color="white", mec="black", ms=6)
        axes.annotate(
            name, (e, n), (7, 5), textcoords="offset points", fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
        )  # fmt: skip
    bar(
        scale,
        figure.add_axes((0.05, 0.055, 0.42, 0.022)),
        "Peak acceleration (g)",
    )
    time = np.arange(records[0].shape[1]) * DT_S
    high = 1.05 * max(np.abs(r[1]).max() for r in records)
    for i, (name, record) in enumerate(zip(TOWNS, records, strict=True)):
        trace = figure.add_axes((0.585, 0.765 - 0.215 * i, 0.40, 0.17))
        trace.plot(time, record[1], color=LINES[0], lw=0.4)
        trace.set(xlim=(0.0, DURATION_S), ylim=(-high, high), ylabel="g")
        trace.set_title(f"{name}, peak {np.abs(record[1]).max():.2g} g", fontsize=11)
        if i < len(TOWNS) - 1:
            trace.set_xticklabels([])
    trace.set_xlabel("Time after the rupture starts (s), north component")
    figure.savefig(Path(output) / "alpine_shaking.png")
    plt.close(figure)

    # The animation.
    scale = bands([0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2], HEAT)
    moving = np.stack(frames)
    pictures = []
    figure = plt.figure(figsize=(6.0, 7.7))
    axes = figure.add_axes((0.02, 0.12, 0.96, 0.83))
    ground_map(axes, land)
    mesh = axes.pcolormesh(*edges, values, cmap=scale.cmap, norm=scale.norm, zorder=0)
    axes.plot(*fault, ".", color="0.6", ms=0.8)
    (broken,) = axes.plot([], [], ".", color="black", ms=2.0)
    axes.plot(*start, "*", color="white", mec="black", ms=14)
    bar(
        scale,
        figure.add_axes((0.08, 0.055, 0.84, 0.02)),
        "RMS acceleration over 2 s (g)",
    )
    for i in range(moving.shape[1]):
        end = (i + 1) * FRAME_S
        values[on_land] = moving[:, i]
        mesh.set_array(values)
        broken.set_data(*fault[:, sources.rupture_time_s <= end])
        axes.set_title(f"{end:.0f} s after the rupture starts")
        figure.canvas.draw()
        pictures.append(np.array(figure.canvas.buffer_rgba())[..., :3])
    # One palette for all frames, so that the GIF stores only the pixels that change.
    film = Image.fromarray(np.concatenate(pictures))
    film = film.quantize(64, dither=Image.Dither.NONE)
    tall, wide, _ = pictures[0].shape
    pictures = [
        film.crop((0, top, wide, top + tall)) for top in range(0, film.height, tall)
    ]
    pictures[0].save(
        Path(output) / "alpine_shaking.gif",
        save_all=True,
        append_images=pictures[1:],
        duration=[*[1000 // FPS] * (len(pictures) - 1), 1500],
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:3])
