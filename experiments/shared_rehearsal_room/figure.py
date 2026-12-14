"""Chronological development on the source's native work, including untouched practice."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.seeking_perspectives.audit import load

from .room import HERE


def main():
    rows = [
        load(p) for p in sorted((HERE / "evidence" / "tape-fresh").glob("*.json.gz"))
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(9, 4), sharex=True, sharey=True, layout="constrained"
    )
    colors = {"unchanged": "#747878", "one_voice": "#ab531c", "ensemble": "#17676c"}
    names = {
        "unchanged": "Unchanged peer",
        "one_voice": "One-part practice",
        "ensemble": "Ensemble practice",
    }
    for i, ax in enumerate(axes):
        channel = np.arange(160) % 3 if i else np.zeros(160, dtype=int)
        # Descriptive blocks of 16 consecutive practice events. The confirmatory
        # comparison used exactly four notes and restarts its rotation at voice 0.
        for world, color in colors.items():
            curves = []
            for row in rows:
                t = np.asarray(row["training_notes"][world])
                b = np.asarray(row["backing"])
                err = (
                    (t[np.arange(160), channel] - b[np.arange(160), channel]) / 4
                ) ** 2
                curves.append(err.reshape(10, 16).mean(axis=1))
            mean = np.mean(curves, axis=0)
            ci = 2.093024 * np.std(curves, axis=0, ddof=1) / np.sqrt(len(curves))
            steps = np.arange(16, 161, 16)
            ax.fill_between(
                steps,
                mean - ci,
                mean + ci,
                color=color,
                alpha=0.10,
                linewidth=0,
            )
            ax.plot(
                steps,
                mean,
                color=color,
                label=names[world],
                linewidth=2,
                linestyle="--" if world == "unchanged" else "-",
            )
        ax.set_title(
            ("Hearing the first part", "Hearing successive parts")[i],
            loc="left",
            fontweight="bold",
        )
        ax.set_xlabel("Independent practice step")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.19)
        ax.set_xticks([16, 48, 80, 112, 144, 160])
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Heard note vs. later backing (mean squared error)")
    axes[1].legend(
        frameon=False, loc="center right", bbox_to_anchor=(1, 0.40), fontsize=9
    )
    fig.savefig(HERE / "hearing-practice.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
