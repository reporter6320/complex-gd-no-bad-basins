"""Write LaTeX tables from out/results.json into paper/."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "out", "results.json")))
P = os.path.join(HERE, "paper")


def deg(d):
    return "$(" + ",".join(map(str, d)) + ")$"


rows = []
for r in R["A_gd"]:
    c, x = r["C"], r["R"]
    tc, tr = c["totals"], x["totals"]
    rows.append(f"{deg(r['degrees'])} & {tc['root'] + tc['slow_root']} & {tc['local_min']} & "
                f"{tc['other'] + tc['diverged']} & {tr['root'] + tr['slow_root']} & {tr['local_min']} & "
                f"{tr['other'] + tr['diverged']} & {x['systems_with_spurious_min']}/{x['systems']} \\\\")
open(os.path.join(P, "table_gd.tex"), "w").write(r"""\begin{table}[ht]
\centering\small
\begin{tabular}{lrrrrrrr}
\toprule
 & \multicolumn{3}{c}{complex ($10\,000$ starts)} & \multicolumn{4}{c}{real ($10\,000$ starts)}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-8}
degrees & root & spur.\ min & other & root & spur.\ min & other & systems w/ spur.\ min\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Outcome of gradient descent from random starts (``root'' includes slow roots).}
\label{tab:gd}
\end{table}
""")

rows = []
for b in R["B_census"]:
    if b["field"] != "C":
        continue
    rb = next(x for x in R["B_census"] if x["field"] == "R" and x["degrees"] == b["degrees"])
    rows.append(f"{deg(b['degrees'])} & {b['false_equilibria']} & {b['strict']} & {b['local_minima']} & "
                f"{rb['false_equilibria']} & {rb['strict']} & {rb['local_minima']} \\\\")
open(os.path.join(P, "table_census.tex"), "w").write(r"""\begin{center}\small
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{complex} & \multicolumn{3}{c}{real}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
degrees & false eq. & strict saddle & local min & false eq. & strict saddle & local min\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{center}
""")
print("lemma max rel err", max(b["lemma_rel_err_max"] for b in R["B_census"] if b["field"] == "C"))
print("max rel lambda_min complex", max(b["rel_lambda_min_max"] for b in R["B_census"] if b["field"] == "C"))
for r in R["A_gd"]:
    print(r["degrees"], round(100 * r["R"]["totals"]["local_min"] / r["R"]["starts"], 1))
