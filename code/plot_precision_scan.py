"""Plot NEES and Gaussian NLL with the parameter-effects curvature prediction."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/bearing-fusion-matplotlib")

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/summary/precision_scan_v2"

METHODS = [
    ("ml_fim", "ML–FIM", "#3673a5", "o", "-"),
    ("cpa", "CPA", "#d58b27", "s", "--"),
    ("svn", "SVN", "#bb414e", "^", "-."),
]

STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "pdf.fonttype": 42,
    "savefig.bbox": None,
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    if manifest["partial"] or manifest["missing"]:
        raise ValueError("Only complete experimental results may be plotted.")

    tables = {}
    for name in (
        "overview.csv",
        "theory_prediction.csv",
    ):
        path = SOURCE / name
        if file_hash(path) != manifest["artifact_sha256"][name]:
            raise ValueError(f"Summary checksum mismatch: {name}")
        with path.open(newline="", encoding="utf-8") as stream:
            tables[name] = list(csv.DictReader(stream))

    overview = [
        row for row in tables["overview.csv"]
        if row["population"] == "common_success"
    ]

    expected = sorted(
        float(case["epsilon_mrad"])
        for case in manifest["config"]["cases"]
    )
    for method, *_ in METHODS:
        selected = [row for row in overview if row["method"] == method]
        if sorted(float(row["epsilon_mrad"]) for row in selected) != expected:
            raise ValueError(f"Missing or duplicate precision points: {method}")

    theory = tables["theory_prediction.csv"]
    if sorted(float(row["epsilon_mrad"]) for row in theory) != expected:
        raise ValueError("Theory and experimental precision points differ.")

    return overview, theory


def new_axes(ylabel):
    fig, ax = plt.subplots(
        figsize=(88 / 25.4, 72 / 25.4),
        layout="constrained",
    )
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9", linewidth=0.5)

    ax.set_xscale("log")
    ax.set_xlim(2, 0.05)
    ax.set_xticks(
        [2, 1, 0.5, 0.2, 0.1, 0.05],
        labels=["2", "1", "0.5", "0.2", "0.1", "0.05"],
    )
    ax.minorticks_off()
    ax.set_xlabel(r"$\varepsilon$ (mrad)")

    return fig, ax


def draw_methods(ax, overview, metric):
    for method, label, color, marker, linestyle in METHODS:
        rows = sorted(
            [row for row in overview if row["method"] == method],
            key=lambda row: float(row["epsilon_mrad"]),
            reverse=True,
        )
        ax.plot(
            [float(row["epsilon_mrad"]) for row in rows],
            [float(row[metric]) for row in rows],
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.2,
            markersize=4,
            label=label,
            zorder=3,
            clip_on=False,
        )


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.pdf")
    fig.savefig(output / f"{name}.png", dpi=300)
    plt.close(fig)


def plot_nees(overview, theory, output):
    fig, ax = new_axes("Mean NEES")
    draw_methods(ax, overview, "mean_nees")

    rows = sorted(
        theory,
        key=lambda row: float(row["epsilon_mrad"]),
        reverse=True,
    )
    # The frozen summary stores chi = kappa_PE / 2; convert only for plotting.
    curvatures = [2 * float(row["chi"]) for row in rows]
    predictions = [3 + 0.75 * curvature**2 for curvature in curvatures]
    for row, prediction in zip(rows, predictions):
        if not math.isclose(
            prediction, float(row["predicted_mean_nees"]), rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError(f"Curvature prediction mismatch: {row['case']}")
    ax.plot(
        [float(row["epsilon_mrad"]) for row in rows],
        predictions,
        color="0.25",
        linestyle=":",
        linewidth=1,
        label="ML–FIM prediction",
        zorder=1,
    )
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=False)
    save_figure(fig, output, "F1_nees_precision")


def plot_nll(overview, output):
    fig, ax = new_axes("Mean Gaussian NLL")
    draw_methods(ax, overview, "mean_nll")
    ax.legend(loc="upper left", frameon=False)
    save_figure(fig, output, "F2_nll_precision")


def main():
    overview, theory = load_data()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "data/figures/precision_scan_v2" / timestamp
    output.mkdir(parents=True, exist_ok=False)

    with plt.rc_context(STYLE):
        plot_nees(overview, theory, output)
        plot_nll(overview, output)

    print(f"Figures saved to: {output}")


if __name__ == "__main__":
    main()
