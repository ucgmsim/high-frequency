"""The look that the README's figures share: banded colours, black text, thin frames."""

from collections.abc import Sequence

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure

mpl.use("Agg")
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.linewidth": 0.8,
        "figure.dpi": 100,
        "savefig.dpi": 160,
    }
)

HEAT = "#e4e2da #ffffcc #ffeda0 #fed976 #feb24c #fd8d3c #fc4e2a #e31a1c #bd0026 #4d0013"
"""An amount from zero, such as acceleration."""
VIRIDIS = (
    "#fde725 #b5de2b #6ece58 #35b779 #1f9e89 #26828e #31688e #3e4989 #482878 #440154"
)
"""A material, such as shear-wave speed."""
LINES = ("#2166ac", "#b2182b", "#1b7837", "#b35806")
"""Colours for lines, in order."""


def bands(edges: Sequence[float], palette: str) -> ScalarMappable:
    """Give each interval between two edges one colour. The last one has no upper end.

    Parameters
    ----------
    edges : Sequence of float
        Edges of the bands, in increasing order.
    palette : str
        Colours to spread over the bands, as hex codes with spaces between them.

    Returns
    -------
    ScalarMappable
        The scale. Its `cmap` and `norm` are what matplotlib's functions take.
    """
    ramp = LinearSegmentedColormap.from_list("ramp", palette.split())
    colours = ramp(np.linspace(0.0, 1.0, len(edges) - 1))
    cmap = ListedColormap(colours).with_extremes(over=colours[-1])
    return ScalarMappable(BoundaryNorm(edges, len(colours)), cmap)


def bar(figure: Figure, scale: ScalarMappable, axes: Axes, title: str) -> None:
    """Draw a colour bar that fills some axes and labels the edge of each band.

    Parameters
    ----------
    figure : Figure
        The figure.
    scale : ScalarMappable
        The bands.
    axes : Axes
        Where to draw it.
    title : str
        What the colours mean, with the unit.
    """
    edges = scale.norm.boundaries
    colours = figure.colorbar(
        scale, cax=axes, orientation="horizontal", spacing="uniform", ticks=edges
    )
    labels = [f"{edge:g}" for edge in edges]
    colours.ax.set_xticklabels([*labels[:-1], f"{labels[-1]}+"])
    colours.ax.set_title(title, fontsize=10)
    colours.ax.tick_params(length=0, labelsize=9)
