"""Draw the README figure from slabs.json and observed.csv. Needs matplotlib.

    python -m pilot.make_figure
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from delta_read.sampling import select_slabs  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures" / "which_pieces.png"
SCAN, SHARE, SEED = "AeroPath_12", 0.15, 42

BLUE, GREY = "#257de0", "#c9c9c9"
INK, INK2, GRID = "#191919", "#666666", "#e9e9e9"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": "#cfcfcf", "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
})


def pieces(ax):
    """One scan: how much the two models disagree in each piece, and which pieces get picked."""
    scans = json.loads((HERE / "slabs.json").read_text())["pairs"]["resunet_15__vs__swin_15"]
    scan = next(s for s in scans if s["patient_id"] == SCAN)
    scan = {k: np.array(scan[k], float) for k in ("a", "b", "y", "sym", "ent")}
    n = len(scan["sym"])
    picked, _ = select_slabs("proportionator_z", scan, round(n * SHARE), np.random.default_rng(SEED))
    x = np.arange(1, n + 1)
    ax.bar(x, scan["sym"], width=0.72, color=[BLUE if i in picked else GREY for i in range(n)], zorder=2)
    ax.scatter(x[picked], np.full(len(picked), -0.15), marker="^", s=30, color=BLUE, clip_on=False, zorder=3)
    ax.set_xlim(0, n + 1)
    ax.set_ylim(0, scan["sym"].max() * 1.08)
    ax.set_xticks([1, n], ["bottom of the scan", "top"], fontsize=9)
    ax.tick_params(axis="x", pad=13)
    for label, side in zip(ax.get_xticklabels(), ("left", "right")):
        label.set_ha(side)
    ax.set_title(f"One scan, cut into {n} pieces.\n{len(picked)} of them are picked to draw by hand (blue).",
                 loc="left", fontsize=10.5, pad=10)
    ax.set_ylabel("Volume where the two models disagree (mL)", fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)


def errors(ax):
    """All nine scans: the error of the comparison for three ways to pick 50 of 338 pieces."""
    with open(HERE / "observed.csv") as fh:
        rmse = {r["policy"]: float(r["rmse_ml2"]) for r in csv.DictReader(fh) if r["budget_pct"] == "15"}
    rows = [("Random pieces", "uniform", GREY), ("Evenly spaced pieces", "systematic_z", GREY),
            ("More where the models disagree", "proportionator_z", BLUE)]
    for y, (name, policy, color) in zip((2, 1, 0), rows):
        ax.barh(y, rmse[policy], height=0.42, color=color, zorder=2)
        ax.text(rmse[policy] + 4, y, f"{rmse[policy]:.0f}", va="center")
        ax.text(0, y + 0.33, name, va="center")
    ax.set_xlim(0, 215)
    ax.set_ylim(-0.5, 2.6)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_title("Nine scans, 50 of 338 pieces drawn.\nError of the comparison. Lower is better.", loc="left", fontsize=10.5, pad=10)
    ax.set_xlabel("Typical error in mL², from 2,000 simulated tries", fontsize=9)


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.45, 1])
    fig.subplots_adjust(left=0.06, right=0.985, top=0.79, bottom=0.13, wspace=0.12)
    pieces(left)
    errors(right)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    fig.text(0.012, 0.98, "Look where the two models disagree", fontsize=14, fontweight="bold", va="top")
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
