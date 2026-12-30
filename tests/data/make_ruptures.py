#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["h5py", "numpy", "pyyaml"]
# ///
"""Reduce stoch slip models to `ruptures.json`, the real ruptures that the tests use.

Usage: make_ruptures.py DEFAULTS_YAML STOCH_FILE...

DEFAULTS_YAML is `workflow/default_parameters/root/defaults.yaml` of ucgmsim/workflow, for
the 1-D velocity model. A `.stoch` file is the text format of `srf2stoch`, from
CyberShake. A `.h5` file is from `generate-stoch`, from the unified validation.
The name of each file is the name of its rupture. The committed file was made from:

- AlpineF2K.stoch, CyberShake NZ v25p11, the median realisation (7 planes)
- WellTeast.stoch, CyberShake NZ v26p5, the median realisation (5 planes)
- nshm2022_208987.stoch, CyberShake cs_nshm_2022, NSHM 2022 rupture 208987, realisation
  R1 (83 planes)
- 2013p613797.h5, 2016p118944.h5, 2016p858055.h5, 2839343.h5 and 2012p498491.h5, the
  unified validation runs of those GeoNet events, December 2026

The output has the geometry, slip and stress parameter of each plane, and nothing else.
"""

import json
import math
import sys
from pathlib import Path
from typing import Any

import h5py  # ty: ignore[unresolved-import]
import numpy as np
import yaml  # ty: ignore[unresolved-import]

STRESS_DROP_BARS = 50.0  # the text format does not hold it, so use the production value


def rounded(grid: np.ndarray) -> list[list[float]]:
    """Keep four significant figures."""
    return [[float(f"{value:.4g}") for value in row] for row in grid]


def read_text(path: Path) -> dict[str, Any]:
    """Read the text format: for each plane two headers, then slip, rise and onset."""
    lines = path.read_text().splitlines()
    planes, hypocentres, at = [], [], 1
    for _ in range(int(lines[0])):
        longitude, latitude, nx, ny, dx, dy = map(float, lines[at].split())
        strike, dip, rake, top, along, down = map(float, lines[at + 1].split())
        slip = np.array([lines[at + 2 + i].split() for i in range(int(ny))], float)
        planes.append(
            {
                "longitude_deg": longitude,
                "latitude_deg": latitude,
                "strike_deg": strike,
                "dip_deg": dip,
                "rake_deg": rake,
                "top_depth_km": top,
                "slip_cm": rounded(slip.reshape(int(ny), int(nx))),
                "stress_drop_bars": [STRESS_DROP_BARS] * int(ny),
            }
        )
        if along > -999.0:  # the planes without the hypocentre have -999.9
            hypocentres.append(top + down * math.sin(math.radians(dip)))
        at += 2 + 3 * int(ny)
    return {
        "cell_length_km": dx,
        "cell_width_km": dy,
        "hypocentre_depth_km": max(hypocentres),
        "planes": planes,
    }


def read_hdf5(path: Path) -> dict[str, Any]:
    """Read the HDF5 format of `generate-stoch`."""
    planes, hypocentres = [], []
    with h5py.File(path) as file:
        for name in sorted(
            (name for name in file if name.startswith("plane_")),
            key=lambda name: int(name.removeprefix("plane_")),
        ):
            group = file[name]
            at = {key: np.ravel(value)[0] for key, value in group.attrs.items()}
            names = {
                "longitude_deg": "longitude",
                "latitude_deg": "latitude",
                "strike_deg": "strike",
                "dip_deg": "dip",
                "rake_deg": "rake",
                "top_depth_km": "dtop",
            }
            plane: dict[str, Any] = {
                key: round(float(at[name]), 4) for key, name in names.items()
            }
            plane["slip_cm"] = rounded(group["slip"][:])
            stress = group["stress_drop"][:]
            plane["stress_drop_bars"] = rounded(stress[:, :1].T)[0]
            planes.append(plane)
            hypocentres.append(
                at["dtop"] + at["dhypo"] * math.sin(math.radians(at["dip"]))
            )
        return {
            "cell_length_km": round(float(np.ravel(file.attrs["dx"])[0]), 4),
            "cell_width_km": round(float(np.ravel(file.attrs["dy"])[0]), 4),
            "hypocentre_depth_km": round(float(max(hypocentres)), 4),
            "planes": planes,
        }


def main(defaults: Path, *stoch: Path) -> None:
    """Write `ruptures.json` beside this script."""
    model = yaml.safe_load(defaults.read_text())["hf_velocity_model_1d"]["model"]
    names = {
        "thickness_km": "thickness",
        "vs_km_s": "Vs",
        "density_g_cm3": "rho",
        "qs": "Qs",
    }
    readers = {".stoch": read_text, ".h5": read_hdf5}
    result = {
        "layers": {key: [row[name] for row in model] for key, name in names.items()},
        "ruptures": {path.stem: readers[path.suffix](path) for path in stoch},
    }
    output = Path(__file__).with_name("ruptures.json")
    output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
