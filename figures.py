"""Figures for the note (reads out/results.json, computes basin slices)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polysys import PolySystem  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
R = json.load(open(os.path.join(OUT, "results.json")))
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, STUCK = "#191919", "#666666", "#191919"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "serif"})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---- Figure 1: share of starts ending at a spurious local minimum
A = R["A_gd"]
labels = ["(" + ",".join(map(str, r["degrees"])) + ")" for r in A]
pr = [100 * r["R"]["totals"]["local_min"] / r["R"]["starts"] for r in A]
pc = [100 * r["C"]["totals"]["local_min"] / r["C"]["starts"] for r in A]
x = np.arange(len(A)); w = 0.38
fig, ax = plt.subplots(figsize=(7.0, 2.7))
ax.bar(x - w / 2 - 0.01, pr, w, color=SERIES[1], label="real system, real starts")
ax.bar(x + w / 2 + 0.01, pc, w, color=SERIES[0], label="complex system, complex starts")
for xi, v in zip(x, pr):
    ax.text(xi - w / 2, v + 0.4, f"{v:.0f}%", ha="center", va="bottom", fontsize=7, color=INK)
for xi, v in zip(x, pc):
    ax.text(xi + w / 2, v + 0.4, "0", ha="center", va="bottom", fontsize=7, color=INK)
ax.set_xticks(x, labels, fontsize=7)
ax.set_xlabel("degrees $(d_1,\\dots,d_n)$")
ax.set_ylabel("runs ending at a bad min (%)")
ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left")
save(fig, "fig_spurious")

# ---- Figure 2: basin slices
rng = np.random.default_rng(5)
# real system with visible spurious basins
for trial in range(200):
    Fr = PolySystem.random((2, 2), "R", rng)
    cr = Fr.eval(rng.normal(size=2))[0]
    test = Fr.gd(cr, 1.5 * rng.normal(size=(300, 2)), maxit=20000)
    if 0.15 < np.mean((test["status"] != 0) & (test["fnorm"] > 1e-4)) < 0.5:
        break
N = 260
g = np.linspace(-3, 3, N)
X, Y = np.meshgrid(g, g)
S = np.stack([X.ravel(), Y.ravel()], 1)
rr = Fr.gd(cr, S, maxit=50000)


def label_roots(zs, ok):
    roots = []
    lab = np.full(len(zs), -1)
    for i in np.where(ok)[0]:
        for j, r0 in enumerate(roots):
            if np.linalg.norm(zs[i] - r0) < 1e-4:
                lab[i] = j; break
        else:
            roots.append(zs[i]); lab[i] = len(roots) - 1
    return lab, roots


lab_r, roots_r = label_roots(rr["z"], rr["fnorm"] <= 1e-4)
stuck_r = (rr["status"] != 0) & (rr["fnorm"] > 1e-4)
Fc = PolySystem.random((2, 2), "C", rng)
zt = (rng.normal(size=2) + 1j * rng.normal(size=2)) / np.sqrt(2)
cc = Fc.eval(zt)[0]
Sc = np.stack([(X + 1j * Y).ravel(), np.full(N * N, zt[1] + 0.3)], 1)
rc = Fc.gd(cc, Sc, maxit=50000)
lab_c, roots_c = label_roots(rc["z"], rc["fnorm"] <= 1e-4)

fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw=dict(wspace=0.35))
for ax, lab, stuck, nroots, title, xl, yl in [
        (axs[0], lab_r, stuck_r, len(roots_r), "real $F:\\mathbb{R}^2\\to\\mathbb{R}^2$", "$x_1$", "$x_2$"),
        (axs[1], lab_c, (rc["status"] != 0) & (rc["fnorm"] > 1e-4), len(roots_c),
         "complex $F:\\mathbb{C}^2\\to\\mathbb{C}^2$ (slice)", "Re $z_1$", "Im $z_1$")]:
    img = lab.copy().astype(float)
    img[stuck] = nroots
    cmap = ListedColormap(SERIES[:nroots] + [STUCK])
    ax.imshow(img.reshape(N, N), origin="lower", extent=[-3, 3, -3, 3], cmap=cmap,
              vmin=-0.5, vmax=nroots + 0.5, interpolation="nearest")
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    pct = 100 * stuck.mean()
    ax.text(0.02, 0.02, f"bad min: {pct:.1f}%", transform=ax.transAxes, fontsize=8,
            color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
save(fig, "fig_basins")
R["fig_basins"] = dict(real_stuck_pct=float(100 * stuck_r.mean()), real_roots=len(roots_r),
                       complex_stuck_pct=float(100 * ((rc["status"] != 0) & (rc["fnorm"] > 1e-4)).mean()), trial=trial, complex_roots=len(roots_c),
                       complex_slice_z2=str(zt[1] + 0.3))

# ---- Figure 3: smallest Hessian eigenvalue at false equilibria (relative), small multiples
cvals = np.concatenate([b["rel_lambda_min_all"] for b in R["B_census"] if b["field"] == "C"])
rvals = np.concatenate([b["rel_lambda_min_all"] for b in R["B_census"] if b["field"] == "R"])
bins = np.linspace(-1, 1, 41)
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.3), sharex=True, gridspec_kw=dict(wspace=0.3))
for ax, vals, col, name in [(axs[0], rvals, SERIES[1], "real"), (axs[1], cvals, SERIES[0], "complex")]:
    ax.hist(vals, bins=bins, color=col, edgecolor="white", linewidth=0.8)
    ax.axvline(0, color=INK2, lw=0.8, ls="--")
    npos = int((vals > 0).sum())
    ax.set_title(f"{name}: {len(vals)} bad critical points, {npos} local minima",
                 fontsize=8, color=INK)
    ax.set_xlabel("$\\lambda_{\\min}/\\max|\\lambda|$")
axs[0].set_ylabel("count")
save(fig, "fig_lambda")
json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print(R["fig_basins"])
