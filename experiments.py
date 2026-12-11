"""Numerical experiments for the note. Writes results.json and figures to ./out/."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polysys import PolySystem, STATUS  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
SEED = 20261211
R = {}


def cgauss(rng, shape, s=1.0):
    return s * (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)


def counts(st):
    return {STATUS[k]: int((st == k).sum()) for k in range(4)}


# ---------------------------------------------------------------- A: complex vs real GD
CONFIGS = [(2, 2), (3, 3), (2, 3), (4, 4), (2, 2, 2), (3, 3, 3), (2, 2, 2, 2), (2, 2, 2, 2, 2)]
NSYS, NSTART, MAXIT = 50, 200, 50000
t0 = time.time()
A = []


def final_class(F, c, r):
    """root / slow-root / spurious local min / saddle-or-other / diverged."""
    out = []
    for z, st, fn in zip(r["z"], r["status"], r["fnorm"]):
        if st == 0:
            out.append("root"); continue
        if st == 2:
            out.append("diverged"); continue
        if fn < 1e-4:
            out.append("slow_root"); continue
        f, J, T, g, H = F.grad_hess(z, c)
        ev = np.linalg.eigvalsh(H)
        out.append("local_min" if ev[0] > -1e-9 * abs(ev).max() else "other")
    return out


for degs in CONFIGS:
    n = len(degs)
    row = {"degrees": list(degs)}
    for field in ("C", "R"):
        rng = np.random.default_rng([SEED, hash(degs) % 10**6, 0 if field == "C" else 1])
        tot = {k: 0 for k in ("root", "slow_root", "local_min", "other", "diverged")}
        sys_with_min = 0
        for _ in range(NSYS):
            F = PolySystem.random(degs, field, rng)
            if field == "C":
                c = F.eval(cgauss(rng, n))[0]
                S = cgauss(rng, (NSTART, n), 1.5)
            else:
                c = F.eval(rng.normal(size=n))[0]
                S = 1.5 * rng.normal(size=(NSTART, n))
            r = F.gd(c, S, maxit=MAXIT)
            cl = final_class(F, c, r)
            for k in cl:
                tot[k] += 1
            sys_with_min += "local_min" in cl
        row[field] = dict(totals=tot, starts=NSYS * NSTART, systems=NSYS,
                          systems_with_spurious_min=int(sys_with_min))
    A.append(row)
    print(degs, row["C"]["totals"], row["R"]["totals"], f"{time.time()-t0:.1f}s", flush=True)
R["A_gd"] = A

# ---------------------------------------------------------------- B: critical-point census
B = []
for degs in [(2, 2), (3, 3), (2, 3), (2, 2, 2)]:
    n = len(degs)
    for field in ("C", "R"):
        rng = np.random.default_rng([SEED, 7, hash(degs) % 10**6, 0 if field == "C" else 1])
        nsys = 20
        n_false = 0; n_strict = 0; n_locmin = 0; n_roots = []; lam = []; lemma_err = []
        for _ in range(nsys):
            F = PolySystem.random(degs, field, rng)
            if field == "C":
                c = F.eval(cgauss(rng, n))[0]
                S = cgauss(rng, (150, n), 2.0)
            else:
                c = F.eval(rng.normal(size=n))[0]
                S = 2.0 * rng.normal(size=(150, n))
            cps = F.critical_points(c, S)
            nr = 0
            for z in cps:
                o = F.classify_critical(z, c)
                if o["is_root"]:
                    nr += 1
                    continue
                n_false += 1
                lmin = float(o["eig"][0])
                lam.append(lmin / max(1e-300, float(np.abs(o["eig"]).max())))
                if lmin < -1e-8 * np.abs(o["eig"]).max():
                    n_strict += 1
                if o["eig"][0] > 1e-8 * np.abs(o["eig"]).max():
                    n_locmin += 1
                if field == "C":
                    he = o["Hw_eig"]
                    lemma_err.append(float(max(abs(he[0] + o["q_abs"]), abs(he[1] - o["q_abs"]))
                                     / max(1e-12, o["q_abs"])))
            n_roots.append(nr)
        B.append(dict(degrees=list(degs), field=field, systems=nsys, false_equilibria=n_false,
                      strict=n_strict, local_minima=n_locmin, roots_found_mean=float(np.mean(n_roots)),
                      bezout=int(np.prod(degs)), rel_lambda_min_max=float(max(lam)) if lam else None,
                      lemma_rel_err_max=float(max(lemma_err)) if lemma_err else None,
                      rel_lambda_min_all=lam))
        print("census", degs, field, n_false, n_strict, n_locmin, np.mean(n_roots), flush=True)
R["B_census"] = B

# ---------------------------------------------------------------- C: degenerate example
rng = np.random.default_rng([SEED, 3])
F = PolySystem([[((1, 0), 1.0)], [((0, 3), 1.0)]], "C")
c = np.array([0.3 + 0.2j, 1.0 + 0.0j])
S = cgauss(rng, (20000, 2), 1.5)
r = F.gd(c, S, maxit=100000)
o = F.classify_critical(np.array([c[0], 0.0]), c)
R["C_degenerate"] = dict(counts=counts(r["status"]), starts=len(S), hessian_eig=o["eig"].tolist(),
                         iters_median=float(np.median(r["iters"])), iters_max=int(r["iters"].max()))
# starts very close to the degenerate saddle
S2 = np.stack([c[0] + cgauss(rng, 5000, 1e-2), cgauss(rng, 5000, 1e-3)], axis=1)
r2 = F.gd(c, S2, maxit=200000)
R["C_degenerate_near"] = dict(counts=counts(r2["status"]), starts=len(S2),
                              iters_median=float(np.median(r2["iters"])), iters_max=int(r2["iters"].max()))
print("degenerate", R["C_degenerate"], R["C_degenerate_near"], flush=True)

# ---------------------------------------------------------------- D: non-proper example F = (z1, z1 z2)
F = PolySystem([[((1, 0), 1.0)], [((1, 1), 1.0)]], "C")
D = []
for label, c in [("generic c=(0.7-0.4i, 1+0.5i)", np.array([0.7 - 0.4j, 1 + 0.5j])),
                 ("near bad set c=(1e-3, 1)", np.array([1e-3, 1.0 + 0j])),
                 ("bad value c=(0, 1)", np.array([0.0, 1.0 + 0j]))]:
    S = cgauss(rng, (4000, 2), 1.5)
    r = F.gd(c, S, maxit=200000, zmax=1e4)
    zn = np.linalg.norm(r["z"], axis=1)
    D.append(dict(case=label, counts=counts(r["status"]), starts=len(S),
                  median_final_norm=float(np.median(zn)), median_final_residual=float(np.median(r["fnorm"]))))
    print("nonproper", D[-1], flush=True)
R["D_nonproper"] = D

with open(os.path.join(OUT, "results.json"), "w") as fh:
    json.dump(R, fh, indent=1)
print("done", f"{time.time()-t0:.1f}s")
