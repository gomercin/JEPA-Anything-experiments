"""Render matched teacher values and subsequent invitations from the committed scores."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.seeking_perspectives.audit import load

HERE = Path(__file__).parent


def main():
    row = load(HERE / "evidence/selection/2401.json.gz")
    peer = json.loads((HERE / "evidence/peer/audit.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    colors = ["#24716b", "#af5638"]
    labels = ["Clarinetist", "Position rule", "Velocity peer", "Velocity rule"]
    for i, c in enumerate(colors):
        data = np.array(row["personal"][i]["actual"]).mean(1)
        left.scatter(
            data[3:7],
            np.arange(4) + (0.12 if i else -0.12),
            color=c,
            s=45,
            label=["Practiced beat", "Practiced phrase"][i],
        )
    left.set(
        yticks=np.arange(4),
        yticklabels=labels,
        xlabel="Solo error after meeting the teacher",
        title="Same drummer, same mixed concert",
    )
    left.set_ylim(3.55, -0.7)
    left.legend(loc="lower center", bbox_to_anchor=(0.5, -0.35), frameon=False, ncol=2)
    labels = ["After a matched meeting", "On the free path"]
    for j, (a, b) in enumerate(
        [("invite_middle_2_1_0", "invite_middle_2_1_1"), ("want_2_0", "want_2_1")]
    ):
        x = np.array([j - 0.13, j + 0.13])
        v = np.column_stack([peer["means"][k]["values"] for k in (a, b)]) * 100
        for line in v:
            right.plot(x, line, color="#aab4bd", alpha=0.7, lw=0.9)
        right.scatter(x, v.mean(0), color=colors, s=55, zorder=3)
    right.set(
        xticks=[0, 1],
        xticklabels=labels,
        ylabel="Decisions to invite the peer (%)",
        title="Hearing a change and finding it",
    )
    right.set_xlim(-0.4, 1.4)
    right.set_ylim(-4, 104)
    for color, label in zip(
        colors, ["Poor / unchanged", "Good / improved"], strict=True
    ):
        right.scatter([], [], color=color, label=label)
    right.legend(loc="lower center", bbox_to_anchor=(0.5, -0.35), frameon=False, ncol=2)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_fontweight("bold")
    fig.savefig(HERE / "who-to-hear.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
