"""Stochastic high-frequency ground motion from a finite fault.

The rupture is a table of point sources. Each source radiates noise, and the record at a
station is the sum. The method is that of Graves & Pitarka (2010, 2015) and Boore
(1983). See PHYSICS.md.

Examples
--------
Simulate a magnitude 6 rupture of 5 by 6 cells at one station:

>>> import numpy as np
>>> import hf_simulation as hf
>>> rng = np.random.default_rng(1)
>>> longitude, latitude, depth = hf.plane_centres(
...     172.0, -43.5, strike_deg=40.0, dip_deg=60.0, top_depth_km=3.0,
...     cell_length_km=2.0, cell_width_km=2.0, shape=(5, 6),
... )
>>> speed = hf.rupture_speed_fraction(depth, hypocentre_depth_km=3.0)
>>> sources = hf.Sources(
...     longitude_deg=longitude,
...     latitude_deg=latitude,
...     depth_km=depth,
...     area_km2=4.0,
...     strike_deg=40.0,
...     dip_deg=60.0,
...     rake_deg=90.0,
...     moment_n_m=1.1e18 / 30,
...     rupture_time_s=np.hypot(*np.indices((5, 6))) * 2.0 / 2.8,
...     rupture_speed_fraction=hf.scatter_rupture_speed(speed, rng=rng),
...     stress_drop_bars=50.0,
... )
>>> layers = hf.Layers(
...     thickness_km=np.array([0.5, 5.0, 0.0]),
...     vs_km_s=np.array([1.0, 3.0, 3.6]),
...     density_g_cm3=np.array([2.1, 2.6, 2.8]),
...     qs=np.array([50.0, 150.0, 180.0]),
... )
>>> station = hf.Station(172.3, -43.4, kappa_s=0.045, q_exponent=0.6)
>>> seed = hf.station_seeds(1234, ["CHCH"])[0]
>>> record = hf.simulate(
...     sources, layers, station, hf.BOORE_THOMPSON_2014,
...     duration_s=40.0, dt_s=0.01, rng=np.random.default_rng(seed), c0=2.1, c_alpha=0.1,
... )
>>> record.shape
(3, 4000)
"""

from hf_simulation.duration import (
    BOORE_THOMPSON_2014,
    BOORE_THOMPSON_2015,
    GRAVES_PITARKA_2010,
    PathDuration,
)
from hf_simulation.grid import Column, GridMedium, level_weights
from hf_simulation.medium import Layers, Medium, Rays, Station
from hf_simulation.simulation import COMPONENTS, simulate, station_seeds
from hf_simulation.sources import (
    Sources,
    concatenate,
    plane_centres,
    rupture_speed_fraction,
    scatter_rupture_speed,
)

__all__ = [
    "BOORE_THOMPSON_2014",
    "BOORE_THOMPSON_2015",
    "COMPONENTS",
    "GRAVES_PITARKA_2010",
    "Column",
    "GridMedium",
    "Layers",
    "Medium",
    "PathDuration",
    "Rays",
    "Sources",
    "Station",
    "concatenate",
    "level_weights",
    "plane_centres",
    "rupture_speed_fraction",
    "scatter_rupture_speed",
    "simulate",
    "station_seeds",
]
