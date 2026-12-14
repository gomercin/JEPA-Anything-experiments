"""Draw the commissioning curves and the later readers' actual opportunities."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .rehearsal import HERE


def main():
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.right": False, "axes.spines.top": False}
    )
    visit = json.loads((HERE / "evidence/visit-fresh/audit.json").read_text())
    relay = json.loads((HERE / "evidence/relay-fresh/audit.json").read_text())
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.0),
        gridspec_kw={"width_ratios": [1.25, 1]},
        layout="constrained",
    )
    x = np.arange(1, 9)
    for alt, label, color in (
        ("discover", "Each discovers independently", "#136e72"),
        ("private", "Each practices privately", "#9e451d"),
        ("conventional", "Each uses the conventional teacher", "#4c5076"),
    ):
        v = np.asarray([r["net"] for r in visit["payback"]["young_" + alt]["families"]])
        avg = v.mean(axis=0)
        ci = 2.093024 * v.std(axis=0, ddof=1) / np.sqrt(len(v))
        left.fill_between(x, avg - ci, avg + ci, color=color, alpha=0.12, lw=0)
        left.plot(x, avg, color=color, label=label, lw=2, marker="o", ms=3)
    left.axhline(0, color="black", lw=0.8)
    left.set(
        xticks=x,
        xlabel="Number of independent young recipients",
        ylabel="Cumulative solo error saved",
        title="When does discovery repay its cost?",
    )
    left.legend(loc="upper left", frameon=False, fontsize=8)
    k = relay["counts"]
    labels = [
        "Later arrivals",
        "Received a later writer’s card",
        "Received an updated C card",
        "Invited C using that update",
    ]
    nums = [
        k["changed_relay_" + key]
        for key in ("openings", "renewed", "C_refresh_available", "C_refresh_asked")
    ]
    bars = right.barh(
        np.arange(4),
        nums,
        color=["#c5c6c7", "#79878a", "#2f898a", "#135d63"],
        height=0.55,
    )
    right.bar_label(bars, padding=4, fontsize=10)
    right.set(
        yticks=np.arange(4),
        yticklabels=labels,
        xlabel="Arrivals across 20 changed communities",
        xlim=(0, 137),
        title="What reached the next musician?",
    )
    right.invert_yaxis()
    right.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax is left else "x", color="#dedede", lw=0.6)
    fig.savefig(HERE / "recommendations.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
