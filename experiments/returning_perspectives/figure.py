"""Render the preselected passage and the four paired contrasts from the archives."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.coupled_oscillators.nonlinear import DuffingSimulator

from .reunion import HERE, ROLES, read
from .verify import EVIDENCE, witnesses


def main():
    report = json.loads((EVIDENCE / "reunion/summary.json").read_text())
    cross = json.loads((EVIDENCE / "identity/summary.json").read_text())
    row = read(EVIDENCE / "reunion/paired.json.gz")[0]
    i, j, d = witnesses(row)["divergent"]
    w = row["witness_data"]
    key = 1000000000 + 10000 * row["seed"] + 100 * ROLES.index("exam")
    states = DuffingSimulator(alpha=0.5, substeps=8).trajectories(128, 64, key)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.5, 4.0),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.25, 1]},
    )
    ax = axes[0]
    ax.axhline(0, color="#b9bdbe", lw=0.8)
    ax.axvspan(8, 16, color="#e7e8e2", alpha=0.7)
    for k, color, marker in ((i, "#0e766e", "o"), (j, "#a34c29", "s")):
        t = row["exam_origins"][k]
        ax.plot(
            np.arange(17),
            states[k, t : t + 17, d + 3].numpy(),
            color=color,
            lw=2.2,
            label=f"Passage {k}",
        )
        ax.scatter(
            8,
            w["old_b"][k][d],
            marker=marker,
            s=52,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=4,
        )
        ax.plot(
            [8, 16], [w["direct_b"]["trained"][k][d]] * 2, ls="--", lw=2, color=color
        )
    ax.set(
        title="Two similar calls on beat eight",
        xlabel="Beats after the forecast origin",
        ylabel="Second oscillator velocity",
        xticks=[0, 4, 8, 12, 16],
    )
    ax.legend(loc="lower left", frameon=False)
    ax.set_xlim(0, 16.3)
    ax = axes[1]
    values = [
        (
            "Retained phrase",
            report["checkpoints"]["160"]["direct"]["trained_vs"]["untrained"],
        ),
        (
            "Refit with 24 examples",
            report["checkpoints"]["160"]["24"]["trained_vs"]["untrained"],
        ),
        ("New velocity change", cross["turn"]["own_trained_vs"]["own_untrained"]),
        ("Own vs other drummer", cross["direct"]["own_trained_vs"]["other_trained"]),
    ]
    ax.axvspan(-5, 5, color="#e7e8e2")
    ax.axvline(0, color="#888", lw=0.8)
    for y, (_, effect) in enumerate(values):
        item = effect["fraction"]
        lo, hi = np.array(item["ci"]) * 100
        x = 100 * item["mean"]
        ax.plot([lo, hi], [y, y], color="#36586a", lw=2)
        ax.scatter(x, y, s=40, color="#173e54", zorder=3)
    ax.set_yticks(range(4), [label for label, _ in values])
    ax.set_ylim(3.55, -0.55)
    ax.set_xlim(-18, 55)
    ax.set_xticks([-10, 0, 10, 20, 30, 40, 50])
    ax.set(xlabel="Paired reduction in error (%)", title="What survived separation")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_fontweight("bold")
    fig.savefig(HERE / "return-forecasts.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
