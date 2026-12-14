"""Show every historical failure and the cost of the new two-source lesson."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .history import HERE


def main():
    hist = json.loads((HERE / "evidence/history/summary.json").read_text())["cases"]
    fresh = json.loads((HERE / "evidence/requests-fresh/summary.json").read_text())
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(10, 4.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.3]},
    )
    for r in hist:
        x = r["exam"]["fallback"]
        y = r["exam"]["voice"]
        both = all(r[k]["voice"] < r[k]["fallback"] for k in ("audit", "exam"))
        left.scatter(
            x,
            y,
            c="#167474" if both else "#95623e",
            s=23,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.35,
        )
    span = [
        min(r["exam"][k] for r in hist for k in ("fallback", "voice")) * 0.9,
        max(r["exam"][k] for r in hist for k in ("fallback", "voice")) * 1.04,
    ]
    left.plot(span, span, color="#73777a", lw=1, ls="--")
    left.set(
        xlim=span,
        ylim=span,
        xlabel="Solo error after the passed-up rehearsal",
        ylabel="Solo error after accepting one part",
    )
    left.set_aspect("equal", adjustable="box")
    left.set_title("The 55 original invitations", loc="left", weight="bold")
    names = [
        "Keep one message",
        "Filter after receipt",
        "One source plus private work",
        "Strong private practice",
    ]
    keys = ["same", "post_filter", "single", "private"]
    for offset, t, color, label in (
        (0.10, "alone", "#185d78", "First solo audition"),
        (-0.10, "retained", "#a25332", "After private practice"),
    ):
        for i, k in enumerate(keys):
            v = fresh[f"0_two_vs_{k}_{t}"]
            x = 100 * v["mean"]
            lo, hi = np.asarray(v["ci"]) * 100
            right.errorbar(
                x,
                3 - i + offset,
                xerr=[[x - lo], [hi - x]],
                fmt="o",
                color=color,
                markersize=4,
                capsize=2,
                label=label if i == 0 else None,
            )
    right.axvline(0, color="#73777a", lw=1)
    right.set_yticks(range(4), names[::-1])
    right.set_ylim(-0.9, 3.55)
    right.set_xlabel("Two requests' reduction in solo error (%)")
    right.set_title("What the young drummer gained", loc="left", weight="bold")
    right.legend(frameon=False, loc="lower center", fontsize=8, ncol=2)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "scope-and-cost.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
