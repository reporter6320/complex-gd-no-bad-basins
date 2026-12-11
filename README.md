# Gradient descent on generic square polynomial systems over ℂ has no bad basins

Working draft by Saumya Roy. **Read the paper:** [`paper/main.pdf`](paper/main.pdf)

## Result

Let F: ℂⁿ → ℂⁿ be a polynomial map with every degree ≥ 2, and run gradient descent on
L(z) = ½‖F(z) − c‖².

- **Hessian lemma.** At any critical point that is not a solution, the Hessian restricted to the
  kernel of the Jacobian is the real part of a complex quadratic form. Unless that form vanishes,
  the point is a strict saddle.
- **Theorem.** If F is generic, then for every c outside a closed null set, every non-solution
  critical point is a strict saddle. Gradient flow, and gradient descent with a small fixed step,
  reach a solution from almost every starting point.
- **Sharpness.** The genericity assumption cannot be dropped from the strict-saddle statement:
  F = (z₁, z₂³) has degenerate saddles. In one variable, the almost-every-start conclusion holds
  without genericity.
- **Open conjecture ("no bad basins").** For every proper polynomial map F and *every* c, almost every
  start reaches a solution.

The numerical evidence uses 8 degree patterns with 10 000 starts each. Complex gradient descent never
got stuck. Real gradient descent got stuck at spurious local minima in 7–26% of runs.

![Basins of attraction, real vs complex](out/fig_basins.png)

## Status

This is a working draft that has not been peer reviewed. Each ingredient (the open mapping theorem,
strict-saddle avoidance, Łojasiewicz, transversality of generic polynomial maps) is standard. I have
not found the lemma or the theorem stated elsewhere. Pointers to prior work are welcome as issues.

## Reproduce

Requirements: Python 3 with numpy, scipy and matplotlib, gcc, and a LaTeX install with latexmk.

```sh
python3 experiments.py   # ~18 min on 2 cores; writes out/results.json
python3 figures.py       # figures into out/
python3 tables.py        # LaTeX tables into paper/
cp out/fig_*.pdf paper/ && cd paper && latexmk -pdf main.tex
```

| File | What it is |
|---|---|
| `gd.c` | Gradient descent with Armijo backtracking, complex and real (compiled automatically) |
| `polysys.py` | Polynomial systems, Hessians, Newton search for critical points |
| `experiments.py` | All experiments |
| `figures.py`, `tables.py` | Figures and tables from `out/results.json` |
| `paper/` | LaTeX source and PDF |

## License

Paper, text and figures are under [CC BY 4.0](LICENSE-CC-BY-4.0.txt). Code is under the [MIT License](LICENSE).
