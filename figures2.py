"""Figure for the network experiments (out/results2.json)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
R = json.load(open(os.path.join(OUT, "results2.json")))
G = R["G_nets"]
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "serif"})

labels, pr, pc = [], [], []
for g in G:
    w = g["student"]
    labels.append(f"{g['act']}\n" + ("x".join(map(str, w)) if len(w) > 1 else f"k={w[0]}"))
    pr.append(100 * g["R"]["counts"]["plateau_min"] / g["R"]["runs"])
    pc.append(100 * g["C"]["counts"]["plateau_min"] / g["C"]["runs"])
x = np.arange(len(G)); w = 0.38
fig, ax = plt.subplots(figsize=(7.0, 2.8))
ax.bar(x - w / 2 - 0.01, pr, w, color=ORANGE, label="real network")
ax.bar(x + w / 2 + 0.01, pc, w, color=BLUE, label="complex network")
for xi, v in zip(x, pr):
    ax.text(xi - w / 2, v + 0.6, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
for xi, v in zip(x, pc):
    ax.text(xi + w / 2, v + 0.6, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
ax.set_xticks(x, labels, fontsize=6.5)
ax.set_ylabel("runs ending at a bad min (%)")
ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right")
fig.savefig(os.path.join(OUT, "fig_nets.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig_nets.png"), dpi=200, bbox_inches="tight")
print("ok")
