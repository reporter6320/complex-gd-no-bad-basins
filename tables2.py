"""LaTeX tables for the non-square and network experiments (out/results2.json -> paper/)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "out", "results2.json")))
P = os.path.join(HERE, "paper")
G = R["G_nets"]

rows = []
for e in R["E_nonsquare"]:
    c, r = e["C"]["totals"], e["R"]["totals"]
    rows.append(f"$\\C^{{{e['m']}}}\\to\\C^{{{e['N']}}}$, degree {e['degree']} & {c['root']} & {c['local_min']} & "
                f"{c['other'] + c['diverged']} & {r['root']} & {r['local_min']} & {r['other'] + r['diverged']} \\\\")
open(os.path.join(P, "table_nonsquare.tex"), "w").write(r"""\begin{table}[ht]
\centering\small
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{complex} & \multicolumn{3}{c}{real}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
map (40 systems $\times$ 200 starts) & solved & bad min & other & solved & bad min & other\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Gradient descent on random polynomial maps with more unknowns than equations ($8\,000$ runs per cell).}
\label{tab:nonsquare}
\end{table}
""")


def arch(g):
    w = g["student"]
    return ("$" + "\\to".join(map(str, w)) + "$") if len(w) > 1 else f"{w[0]}"


rows = []
for g in G:
    c, r = g["C"]["counts"], g["R"]["counts"]
    depth = len(g["student"])
    rows.append(f"{g['act']} & {depth} & {arch(g)} & {g['C']['runs']} & "
                f"{c['global_']} & {c['plateau_min']} & {c['plateau_saddle'] + c['undecided']} & {c['diverged']} & "
                f"{r['global_']} & {r['plateau_min']} & {r['plateau_saddle'] + r['undecided']} & {r['diverged']} \\\\")
open(os.path.join(P, "table_nets.tex"), "w").write(r"""\begin{table}[ht]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrrrrrrrrr}
\toprule
 & & & & \multicolumn{4}{c}{complex} & \multicolumn{4}{c}{real}\\
\cmidrule(lr){5-8}\cmidrule(lr){9-12}
act. & depth & width & runs & zero loss & bad min & other & blew up & zero loss & bad min & other & blew up\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Training a student network on $N=12$ samples labelled by a teacher of width 3 (same depth and
activation). Runs are split evenly over 10 datasets (1\,000 runs, at most $4\times10^4$ steps) or 5 datasets (300 runs, at most $2\times10^4$ steps). \emph{Zero loss}: final loss below $10^{-6}$ times the initial loss. \emph{Bad min}: the run stopped
(gradient below $10^{-5}$ relative to the residual) at a point whose Hessian, computed numerically, has no
negative eigenvalue. \emph{Other}: still going down when the step budget ran out, or stopped at a saddle.
\emph{Blew up}: the weights ran into a point where $\tanh$ is infinite.}
\label{tab:nets}
\end{table}
""")
print("ok", len(G))
