# Gradient descent solves almost every polynomial system over the complex numbers

Working draft by Saumya Roy. **Read the paper:** [`paper/main.pdf`](paper/main.pdf)

## The idea in one paragraph

To solve equations F(z) = c, run gradient descent on the loss L(z) = ½‖F(z) − c‖². With real numbers
this often fails: gradient descent can stop at a local minimum that is not a solution (a *bad local
minimum*). With complex numbers it almost never does. At a point where the gradient is zero but F(z) ≠ c,
the Jacobian is singular. Multiplying a direction in its kernel by a complex phase turns uphill curvature
into downhill curvature, so there is always a way down.

## Results

- **Main theorem.** For almost every polynomial system (any degrees, as many equations as unknowns) and
  for *every* target c, every critical point is a solution or a strict saddle. Gradient flow reaches a
  solution from almost every starting point, and so does gradient descent with a small enough fixed step
  on any bounded region of starting points.
- **More unknowns than equations.** The same holds for maps ℂᵐ → ℂᴺ with m ≥ N and every target, except
  that a trajectory may also run off to infinity. An *escape lemma* shows this can happen at positive loss
  only if the trajectory approaches an *asymptotic critical value* of the map.
- **Complex neural networks.** For any network with holomorphic activations, a bad local minimum can only
  sit where the set of weights giving the same outputs is larger than usual. We prove that dead units
  (output weight 0) are never bad local minima. The rest of Liu's conjecture is open.
- **Open conjecture.** For every polynomial map that grows at infinity (not just almost every one) and every
  target, almost every start reaches a solution. We prove this in one variable.
- **What is not new.** The curvature lemmas are elementary and close to a classical identity
  (Andreotti–Frankel). Section 8 of the paper discusses related work, including the Mixed Newton Method
  papers by Bakhurin, Hildebrand et al.

## Experiments

| Setting | Real: runs ending at a bad local minimum | Complex |
|---|---|---|
| Square polynomial systems (8 degree patterns, 10 000 runs each) | 7–26% | 0 |
| Polynomial maps with more unknowns (5 settings, 8 000 runs each) | up to 7% | 0 |
| One-hidden-layer networks, quadratic activation (3 widths, 1 000 runs each) | 0.6–13% | 0 |
| Other networks (cubic, tanh, two layers; 10 settings, 300 runs each) | 8 of 3 000 runs | 0 |

Complex networks did not always train *faster*. With tanh activations, and for some two-layer networks,
complex runs were slower than real ones within the same step budget. The theory is about not getting
stuck. It says nothing about speed.

![Where gradient descent ends, real vs complex](out/fig_basins.png)

## Status

This is a working draft that has not been peer reviewed. An independent check of every proof and citation
was done, and its corrections are included. The tools used (the open mapping theorem, saddle avoidance, the
Łojasiewicz inequality, transversality of almost every polynomial map) are standard. I have not found the
main theorems stated elsewhere. If you know of prior work, please open an issue.

## Reproduce

Requirements: Python 3 with numpy, scipy and matplotlib, gcc, and a LaTeX install with latexmk.

```sh
python3 experiments.py            # square systems, ~18 min on 2 cores -> out/results.json
python3 experiments2.py           # more unknowns + all networks (long) -> out/results2.json
python3 figures.py && python3 figures2.py
python3 tables.py && python3 tables2.py
cp out/fig_*.pdf paper/ && cd paper && latexmk -pdf main.tex
```

How the published network numbers were produced: the three quadratic one-layer rows come from
`experiments2.py` (10 datasets × 100 runs, up to 4×10⁴ steps; saved in `out/results2_part1.json`). The
other rows come from `experiments_nets.py` (5 datasets × 60 runs, up to 2×10⁴ steps), run as two parallel
jobs (`out/results_nets_a.json`, `out/results_nets_b.json`). All of these were merged into
`out/results2.json`. Those runs seeded each setting with Python's string hash, which changes from one
process to the next. The code now uses a fixed seed, so a rerun will give slightly different counts.

| File | What it is |
|---|---|
| `gd.c` | Gradient descent with backtracking, complex and real, any number of unknowns and equations |
| `polysys.py` | Polynomial systems, Hessians, Newton search for critical points |
| `nets.py` | Small complex and real networks with exact gradients |
| `experiments*.py` | All experiments |
| `figures*.py`, `tables*.py` | Figures and LaTeX tables from the results |
| `paper/` | LaTeX source and PDF |

## License

Paper, text and figures are under [CC BY 4.0](LICENSE-CC-BY-4.0.txt). Code is under the [MIT License](LICENSE).
