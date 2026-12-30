"""Ruptures, models of the ground and settings that the tests share."""

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
from hypothesis import strategies as st

from hf_simulation import duration, medium, simulation, sources
from hf_simulation.types import Matrix

CRUST = medium.Layers(
    thickness_km=np.array([0.1, 0.4, 2.0, 5.0, 12.0, np.inf]),
    vs_km_s=np.array([0.5, 1.2, 2.4, 3.4, 3.3, 4.5]),  # with a low-velocity layer
    density_g_cm3=np.array([1.8, 2.0, 2.4, 2.7, 2.7, 3.3]),
    qs=np.array([25.0, 60.0, 120.0, 170.0, 165.0, 225.0]),
)
STATION = medium.Station(172.2, -43.4, kappa_s=0.045, q_exponent=0.6)

_REAL = json.loads(
    Path(__file__).with_name("data").joinpath("ruptures.json").read_text()
)
REAL_RUPTURES: dict[str, dict[str, Any]] = _REAL["ruptures"]
NEW_ZEALAND = medium.Layers(**{k: np.array(v) for k, v in _REAL["layers"].items()})
"""The 1-D model that production uses."""

LAYER = st.tuples(
    st.floats(0.05, 20.0),  # thickness, km
    st.floats(0.3, 5.0),  # shear-wave speed, km/s
    st.floats(1.6, 3.5),  # density, g/cm^3
    st.floats(10.0, 500.0),  # Q
)


@st.composite
def crusts(draw: st.DrawFn, *, max_layers: int = 6) -> medium.Layers:
    """Any stack of layers, with speeds that rise or fall with depth."""
    rows = draw(st.lists(LAYER, min_size=1, max_size=max_layers))
    return medium.Layers(*np.array(rows).T)


def make_sources(**columns: Any) -> sources.Sources:
    """Sources at 10 km depth in Canterbury, with any columns replaced."""
    defaults: dict[str, Any] = {
        "longitude_deg": 172.0,
        "latitude_deg": -43.5,
        "depth_km": 10.0,
        "area_km2": 4.0,
        "strike_deg": 40.0,
        "dip_deg": 60.0,
        "rake_deg": 120.0,
        "moment_n_m": 1e17,
        "rupture_time_s": 0.0,
        "rupture_speed_fraction": 0.8,
        "stress_drop_bars": 50.0,
    }
    return sources.Sources(**(defaults | columns))


def simulate(
    rupture: sources.Sources,
    seed: int = 0,
    ground: medium.Medium = CRUST,
    station: medium.Station = STATION,
    **settings: float,
) -> Matrix:
    """A record, with any of the numbers replaced."""
    options = {"duration_s": 40.0, "dt_s": 0.01, "c0": 2.0, "c_alpha": 0.1} | settings
    rng = np.random.default_rng(seed)
    return simulation.simulate(
        rupture, ground, station, duration.BOORE_THOMPSON_2014, rng=rng, **options
    )


def real_rupture(name: str) -> sources.Sources:
    """A rupture from CyberShake or the unified validation. See data/make_ruptures.py."""
    rupture = REAL_RUPTURES[name]
    length, width = rupture["cell_length_km"], rupture["cell_width_km"]
    planes = []
    for plane in rupture["planes"]:
        slip_m = np.array(plane["slip_cm"]) / 100.0
        longitude, latitude, depth = sources.plane_centres(
            plane["longitude_deg"],
            plane["latitude_deg"],
            strike_deg=plane["strike_deg"],
            dip_deg=plane["dip_deg"],
            top_depth_km=plane["top_depth_km"],
            cell_length_km=length,
            cell_width_km=width,
            shape=slip_m.shape,
        )
        table = make_sources(
            longitude_deg=longitude,
            latitude_deg=latitude,
            depth_km=depth,
            area_km2=length * width,
            strike_deg=plane["strike_deg"],
            dip_deg=plane["dip_deg"],
            rake_deg=plane["rake_deg"],
            rupture_speed_fraction=sources.rupture_speed_fraction(
                depth, rupture["hypocentre_depth_km"]
            ),
            stress_drop_bars=np.array(plane["stress_drop_bars"])[:, None],
        )
        speed, density = NEW_ZEALAND.properties_at(table)
        # Rigidity in Pa, slip in m and area in m^2.
        moment = 1e15 * density * speed**2 * slip_m.ravel() * table.area_km2
        planes.append(dataclasses.replace(table, moment_n_m=moment))
    whole = sources.concatenate(planes)
    return whole.where(whole.moment_n_m > 0.0)
