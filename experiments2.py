"""Non-square experiments: random polynomial maps C^m -> C^N and small networks.
Writes out/results2.json."""
import json
import zlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from polysys import PolySystem, STATUS  # noqa: E402
from nets import Net, train  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
SEED = 20261212
R = {}
t0 = time.time()


def cg(rng, shape, s=1.0):
    return s * (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)


# ------------------------------------------------ E: non-square polynomial maps
E = []
for (m, N, d) in [(3, 2, 2), (4, 2, 2), (4, 3, 2), (5, 3, 2), (3, 2, 3)]:
    row = dict(m=m, N=N, degree=d)
    for field in ("C", "R"):
        rng = np.random.default_rng([SEED, m, N, d, field == "R"])
        tot = dict(root=0, local_min=0, other=0, diverged=0)
        nsys = 40
        for _ in range(nsys):
            F = PolySystem.random([d] * N, field, rng, nvars=m)
            if field == "C":
                c = F.eval(cg(rng, m))[0]; S = cg(rng, (200, m), 1.5)
            else:
                c = F.eval(rng.normal(size=m))[0]; S = 1.5 * rng.normal(size=(200, m))
            r = F.gd(c, S, maxit=50000, zmax=1e4)
            for z, st, fn in zip(r["z"], r["status"], r["fnorm"]):
                if st == 2:
                    tot["diverged"] += 1
                elif fn < 1e-4:
                    tot["root"] += 1
                else:
                    _, _, _, _, H = F.grad_hess(z, c)
                    ev = np.linalg.eigvalsh(H)
                    tot["local_min" if ev[0] > -1e-9 * abs(ev).max() else "other"] += 1
        row[field] = dict(totals=tot, starts=nsys * 200)
    E.append(row)
    print("nonsquare", m, N, d, row["C"]["totals"], row["R"]["totals"], f"{time.time()-t0:.0f}s", flush=True)
R["E_nonsquare"] = E

# census of false equilibria for non-square complex maps
Ec = []
for (m, N, d) in [(3, 2, 2), (4, 3, 2)]:
    rng = np.random.default_rng([SEED, 99, m, N])
    nf = ns = 0; lam = []; lem = []
    for _ in range(15):
        F = PolySystem.random([d] * N, "C", rng, nvars=m)
        c = F.eval(cg(rng, m))[0]
        for z in F.critical_points(c, cg(rng, (120, m), 2.0)):
            o = F.classify_critical(z, c)
            if o["is_root"]:
                continue
            nf += 1
            rel = o["eig"][0] / abs(o["eig"]).max()
            lam.append(float(rel)); ns += rel < -1e-8
            lem.append(float(max(abs(o["Hw_eig"][0] + o["q_abs"]), abs(o["Hw_eig"][1] - o["q_abs"])) / max(o["q_abs"], 1e-12)))
    Ec.append(dict(m=m, N=N, degree=d, false_equilibria=nf, strict=int(ns),
                   rel_lambda_min_max=max(lam) if lam else None, lemma_rel_err_max=max(lem) if lem else None))
    print("census nonsquare", Ec[-1], flush=True)
R["E_census"] = Ec
json.dump(R, open(os.path.join(OUT, "results2.json"), "w"), indent=1)

# ------------------------------------------------ G: networks
CONF = [("quad", [3], [3]), ("quad", [3], [4]), ("quad", [3], [6]),
        ("cubic", [3], [3]), ("cubic", [3], [4]), ("cubic", [3], [6]),
        ("tanh", [3], [3]), ("tanh", [3], [4]), ("tanh", [3], [6]),
        ("quad", [3, 3], [3, 3]), ("quad", [3, 3], [4, 4]),
        ("tanh", [3, 3], [3, 3]), ("tanh", [3, 3], [4, 4])]
D_IN, NSAMP, NDATA, NINIT, MAXIT = 3, 12, 10, 100, 40000


def hess_eigs(net, X, y, th, field, h=1e-5):
    """Eigenvalues of the real Hessian of L at th, by central differences of the gradient."""
    P = net.P
    def rg(t):
        _, g = net.loss_grad(t[None, :], X, y)
        g = g[0]
        return np.concatenate([g.real, g.imag]) if field == "C" else g.real
    dim = 2 * P if field == "C" else P
    H = np.zeros((dim, dim))
    for a in range(dim):
        e = np.zeros(P, complex if field == "C" else float)
        if a < P:
            e[a] = h
        else:
            e[a - P] = 1j * h
        H[:, a] = (rg(th + e) - rg(th - e)) / (2 * h)
    return np.linalg.eigvalsh(0.5 * (H + H.T))
G = []
for act, tw, sw in CONF:
    row = dict(act=act, teacher=tw, student=sw)
    for field in ("C", "R"):
        rng = np.random.default_rng([SEED, 5, zlib.crc32(repr((act, tw, sw)).encode()), field == "R"])
        net, teacher = Net(D_IN, sw, act), Net(D_IN, tw, act)
        cnt = dict(global_=0, plateau_min=0, plateau_saddle=0, diverged=0, undecided=0)
        hess_checked = 0
        rels = []
        for _ in range(NDATA):
            if field == "C":
                X = cg(rng, (NSAMP, D_IN)); tt = cg(rng, (1, teacher.P)); th0 = cg(rng, (NINIT, net.P))
            else:
                X = rng.normal(size=(NSAMP, D_IN)); tt = rng.normal(size=(1, teacher.P)); th0 = rng.normal(size=(NINIT, net.P))
            y = teacher.forward(tt, X)[0][0]
            th, Lf, gf, L0, st = train(net, X, y, th0, maxit=MAXIT)
            rel = Lf / L0
            for i, (s, r_) in enumerate(zip(st, rel)):
                rels.append(float(r_))
                if s == 2:
                    cnt["diverged"] += 1
                elif r_ < 1e-6:
                    cnt["global_"] += 1
                elif gf[i] / np.sqrt(Lf[i]) < 1e-5:
                    ev = hess_eigs(net, X, y, th[i], field)
                    hess_checked += 1
                    cnt["plateau_min" if ev[0] > -1e-6 * abs(ev).max() else "plateau_saddle"] += 1
                else:
                    cnt["undecided"] += 1
        row[field] = dict(counts=cnt, runs=NDATA * NINIT, params=net.P, samples=NSAMP,
                          rel_loss_quantiles=[float(q) for q in np.quantile(rels, [0.5, 0.9, 0.99])])
        json.dump(R | {"G_nets_partial": G + [row]}, open(os.path.join(OUT, "results2.json"), "w"), indent=1)
    G.append(row)
    print("net", act, sw, row["C"]["counts"], row["R"]["counts"], f"{time.time()-t0:.0f}s", flush=True)
R["G_nets"] = G

json.dump(R, open(os.path.join(OUT, "results2.json"), "w"), indent=1)
print("done", f"{time.time()-t0:.0f}s")
