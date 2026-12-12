"""Plot the saved annual-education standardized curves and simultaneous bands.

Run from the repository root with Python, NumPy, and Matplotlib installed:
    python3 rep_scripts/plot_heterogeneity_curves.py

The estimates and 95% studentized-max bootstrap bands are read unchanged from
the existing inference artifacts; no models are refitted. Age and education
use each outcome's own saved moderator grid. Time uses year_common targets.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SOURCE = ROOT / "npiv/neural/full_neural_heterogeneity/annual_educ"
OUTCOMES = (
    ("pc_19", "(a) Crime concerns"),
    ("pc_20", "(b) Preventive behavior"),
    ("vict_agreg", "(c) Victimization"),
)
CURVES = {
    "age": ("curve/age", "Mean age of respondents (years)"),
    "education": (
        "curve/educ", "Completed secondary education or more (%)"
    ),
    "time": ("year_common", "Year"),
}
COLOR = "#285F82"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path, help="Also save PNG previews here.")
    args = parser.parse_args()
    destination = PAPER / "figures"
    destination.mkdir(exist_ok=True)
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    with (SOURCE / "inference/heterogeneity_inference.csv").open() as stream:
        estimates = {
            (row["outcome"], row["target"]): float(row["point_estimate"])
            for row in csv.DictReader(stream)
        }
    bands = {
        (record["outcome"], record["curve"]): record
        for record in json.loads((SOURCE / "inference/joint_curve_tests.json").read_text())
    }
    definitions = {
        outcome: json.loads((SOURCE / outcome / "target_definitions.json").read_text())
        for outcome, _ in OUTCOMES
    }
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })

    for name, (family, xlabel) in CURVES.items():
        fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.11, right=0.99, top=0.86, bottom=0.28, wspace=0.13)
        all_x, all_bounds = [], []
        for ax, (outcome, title) in zip(axes, OUTCOMES):
            band = bands[outcome, family]
            definition = definitions[outcome]
            if name == "time":
                x = np.asarray(definition["years"], dtype=float)
                expected_targets = [f"year_common/{year}" for year in definition["years"]]
            else:
                moderator = "educ" if name == "education" else "age"
                x = np.asarray(definition["moderators"][moderator]["grid"])
                if name == "education":
                    x = 100 * x
                expected_targets = [
                    f"{family}/p{percentile}" for percentile in definition["curve_percentiles"]
                ]
            assert band["points"] == expected_targets
            assert band["replicates"] == 399
            point = np.array([estimates[outcome, target] for target in band["points"]])
            low, high = np.asarray(band["band_low"]), np.asarray(band["band_high"])
            assert np.isfinite([point, low, high]).all()
            np.testing.assert_allclose((low + high) / 2, point, atol=1e-12)

            ax.fill_between(x, low, high, color=COLOR, alpha=0.17, linewidth=0)
            ax.plot(x, low, color=COLOR, alpha=0.35, linewidth=0.5)
            ax.plot(x, high, color=COLOR, alpha=0.35, linewidth=0.5)
            ax.axhline(0, color="0.40", linestyle=(0, (3, 3)), linewidth=0.65)
            ax.plot(x, point, color=COLOR, marker="o", markersize=3, linewidth=1.3)
            ax.set_title(title, pad=8)
            ax.grid(axis="y", color="0.92", linewidth=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(length=3, width=0.6)
            all_x.extend(x)
            all_bounds.extend(low)
            all_bounds.extend(high)

        span = max(all_x) - min(all_x)
        axes[0].set_xlim(min(all_x) - 0.06 * span, max(all_x) + 0.06 * span)
        ymin = np.floor((min(all_bounds) - 0.12) * 2) / 2
        ymax = np.ceil((max(all_bounds) + 0.12) * 2) / 2
        axes[0].set_ylim(ymin, ymax)
        axes[0].set_yticks(np.arange(np.ceil(ymin), np.floor(ymax) + 1))
        axes[0].set_ylabel("Standardized AMTE\n(outcome units per unit of $A$)", labelpad=7)
        axes[0].set_xticks({
            "age": [40, 42, 44, 46, 48],
            "education": [45, 55, 65, 75],
            "time": [2008, 2011, 2014, 2017],
        }[name])
        fig.supxlabel(xlabel, x=0.55, y=0.12, fontsize=9)
        fig.legend(
            handles=[
                Line2D([], [], color=COLOR, marker="o", markersize=3, linewidth=1.3,
                       label="Standardized estimate"),
                Patch(facecolor=COLOR, alpha=0.17, label="95% simultaneous confidence band"),
            ],
            loc="lower center", bbox_to_anchor=(0.55, 0.005), ncol=2,
            frameon=False, fontsize=8, handlelength=2,
        )
        output = destination / f"heterogeneity_{name}.pdf"
        fig.savefig(output, metadata={
            "Title": f"Standardized immigration slopes by {name}",
            "Subject": "Annual education; saved 399-draw, within-curve 95% simultaneous bootstrap bands",
            "CreationDate": None, "ModDate": None,
        })
        if args.preview_dir:
            fig.savefig(args.preview_dir / f"heterogeneity_{name}.png", dpi=200)
        plt.close(fig)
        print(output.relative_to(PAPER.parent))


if __name__ == "__main__":
    main()
