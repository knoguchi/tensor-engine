"""One common intensity scale for initial conditions, forecasts and verification."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

data = np.load("arkansas.npz")
colors = ListedColormap(
    [
        "#eff3f6",
        "#bddcf3",
        "#61bbdc",
        "#2877bc",
        "#20a278",
        "#a3c740",
        "#ffce44",
        "#f17a31",
        "#ca2f48",
        "#771d65",
    ]
)
bounds = [0, 0.1, 0.5, 1, 2, 5, 10, 20, 30, 50, 100]
norm = BoundaryNorm(bounds, len(colors.colors), clip=True)
ink = "#112e47"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": "#97a9b7",
    }
)
f, axes = plt.subplots(2, 2, figsize=(11.6, 9.6))
f.subplots_adjust(
    left=0.073, right=0.977, top=0.852, bottom=0.132, wspace=0.13, hspace=0.26
)
f.text(
    0.074,
    0.942,
    "One hour of rainfall evolution over Arkansas",
    fontsize=22,
    weight="bold",
)
f.text(
    0.074,
    0.905,
    "01 MAY 2025    /    01:00 → 02:00 UTC     •     Instantaneous precipitation rate     •     NOAA MRMS verification",
    fontsize=11,
)
for ax, k, title in zip(
    axes.flat,
    ["analysis", "motion", "te", "observed"],
    [
        "01:00   Initial radar field",
        "02:00   Previous translation forecast",
        "02:00   Tensor Engine forecast  ·  6 km",
        "02:00   Observed radar field",
    ],
):
    im = ax.imshow(
        data[k],
        origin="upper",
        extent=[-95.6, -91.12, 32.4, 35.6],
        aspect=1 / np.cos(np.deg2rad(34)),
        cmap=colors,
        norm=norm,
        interpolation="nearest",
    )
    ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=8)
    ax.set_xticks([-95, -94, -93, -92], ["95°W", "94°W", "93°W", "92°W"])
    ax.set_yticks([33, 34, 35], ["33°N", "34°N", "35°N"])
    ax.tick_params(length=0, pad=5, labelsize=9)
    ax.grid(alpha=0.18, color=ink, linewidth=0.6)
cb = f.colorbar(
    im,
    cax=f.add_axes([0.125, 0.068, 0.75, 0.021]),
    orientation="horizontal",
    ticks=bounds[:-1],
    extend="max",
)
cb.set_label("Precipitation rate (mm/h)")
f.savefig("arkansas.png", dpi=145)
