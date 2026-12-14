"""Plot the frozen seed-level contrasts directly from the three scored panels."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent


def summary(panel):
    return json.loads((HERE / "evidence" / panel / "summary.json").read_text())


def main():
    first, second, last = (summary(k) for k in ("first", "second", "lesson"))
    cells = [
        ("Position at beat 8", "after rehearsal", first["trained_vs"]["untrained"]),
        (
            "Position at beat 8",
            "after 160 more solo updates",
            last["160"]["position"]["trained_vs_untrained"],
        ),
        (
            "Displacement, beats 4–12",
            "24 own examples",
            second["changing_motion"]["trained_vs"]["untrained"]["24"],
        ),
        (
            "Displacement, beats 4–12",
            "after 160 more solo updates, 24 examples",
            last["160"]["displacement"]["trained_vs_untrained"],
        ),
        (
            "Displacement, stronger coupling",
            "same old forecast, 24 examples",
            second["changed_coupling"]["trained_vs"]["untrained"]["24"],
        ),
    ]
    fig, axis = plt.subplots(figsize=(10.2, 4.65))
    fig.subplots_adjust(left=0.385, right=0.97, top=0.88, bottom=0.22)
    axis.axvspan(-5, 5, color="#eae9e3")
    axis.axvline(0, color="#777674", lw=0.9)
    for i, (name, subtitle, stats) in enumerate(cells):
        y = 4 - i
        point = 100 * stats["fraction"]["mean"]
        low, high = (100 * x for x in stats["fraction"]["ci"])
        color = "#95443a" if high < -5 else "#17645a" if low > 5 else "#4b5360"
        axis.errorbar(
            point,
            y,
            xerr=[[point - low], [high - point]],
            fmt="o",
            capsize=4,
            color=color,
            lw=2,
            ms=7,
        )
        axis.text(
            -0.035,
            y + 0.10,
            name,
            transform=axis.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=11,
            weight="bold",
        )
        axis.text(
            -0.035,
            y - 0.16,
            subtitle,
            transform=axis.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=9,
            color="#54585b",
        )
        axis.text(
            point,
            y + 0.18,
            f"{point:+.1f}%",
            ha="center",
            va="bottom",
            color=color,
            fontsize=9,
        )
    axis.set_xlim(-70, 72)
    axis.set_ylim(-0.45, 4.65)
    axis.set_yticks([])
    axis.set_xticks(range(-60, 61, 20))
    axis.set_xlabel(
        "Reduction in solo forecast error after trained versus untrained drummer rehearsal (%)",
        labelpad=9,
        fontsize=10,
    )
    axis.grid(axis="x", alpha=0.13)
    for side in ("left", "top", "right"):
        axis.spines[side].set_visible(False)
    fig.text(0.035, 0.95, "What survived rehearsal?", fontsize=17, weight="bold")
    fig.text(
        0.035,
        0.05,
        "Points are paired means across 20 independent pairs per panel. Bars show 95% intervals. Shading marks the ±5% practical margin.",
        fontsize=9,
    )
    fig.savefig(HERE / "solo-forecasts.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
