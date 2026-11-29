# Simplex Bases as Certificates for Every Linear-Programming Outcome

[![tests](https://github.com/Mohammed-Ayman-2023/simplex-bases-as-certificates/actions/workflows/tests.yml/badge.svg)](https://github.com/Mohammed-Ayman-2023/simplex-bases-as-certificates/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24659839.svg)](https://doi.org/10.5281/zenodo.24659839)

This repository contains the code and paper sources for the preprint
**"Simplex Bases as Certificates for Every Linear-Programming Outcome"**
by Mohammed Ayman Elboghdadi (Brownian Labs; Zewail City of Science and Technology).

📄 Paper: [`paper/simplex_bases_as_certificates.pdf`](paper/simplex_bases_as_certificates.pdf)

## What it is

A linear program (LP) ends in exactly one of four ways: a unique optimum, many optima,
infeasibility, or unboundedness. Most solvers report only a status code.

This project is a small, tested two-phase **revised simplex method** in Python. With every
answer it returns a **certificate**, a short proof that you can check yourself:

| Outcome | Certificate returned |
|---|---|
| Optimum | primal solution `x*` and dual values `λ` with equal objective values |
| Many optima | a second optimal vertex, or an optimal ray |
| Unbounded | a ray `δ ≥ 0` with `Aδ = 0` and `cᵀδ < 0` |
| Infeasible | a Farkas vector `λ` with `Aᵀλ ≤ 0` and `bᵀλ > 0` |
| Redundant rows | the rows removed during Phase I |
| Cycling | the cycle itself, followed by a switch to Bland's rule |

A separate routine (`rsm/certificates.py`) checks each certificate using only the problem
data. On 163 test LPs every status agrees with HiGHS, and every certificate passes this check.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests            # 156 tests
```

```python
from rsm import LPProblem, solve
from rsm.certificates import verify

# Max 3x1 + 2x2  s.t.  2x1 + x2 <= 2,  3x1 + 4x2 >= 12   (infeasible)
p = LPProblem(c=[3, 2], A=[[2, 1], [3, 4]], b=[2, 12],
              senses=["<=", ">="], objective="max")
res = solve(p)
print(res.status)                    # infeasible
print(res.phase1.phase.lam)          # Farkas vector: [-4.  1.]
print(verify(res))   # {'status': 'infeasible', 'farkas_dual': 0.0, 'farkas_value': 4.0}
```

`solve()` options:

- `rule`: `"dantzig"`, `"bland"` or `"steepest_edge"`
- `basis_method`: `"lu"`, `"pfi"` or `"explicit"`
- `anticycling`: `"auto"` or `"none"`
- `refactor_every`, `tol`, `max_iter`

## Reproducing the paper

```bash
python run_all.py            # all tables and figures (about 3 minutes)
python run_all.py --quick    # smaller benchmarks
cd paper && latexmk -pdf main.tex
```

`run_all.py` overwrites `paper/generated` and `paper/figures`. To keep the published
versions and write the new results elsewhere, set:

```bash
RSM_OUT=/tmp/gen RSM_FIG=/tmp/fig python run_all.py
```

Random instances use fixed seeds, so iteration logs, pivot counts, errors and certificates
reproduce exactly. Wall-clock times depend on the machine.

## Repository layout

| Path | Contents |
|---|---|
| `rsm/problem.py` | LP description and conversion to standard form |
| `rsm/basis.py` | B⁻¹ as explicit inverse, product form (PFI), or LU + eta file; FTRAN / BTRAN / update |
| `rsm/pricing.py` | Dantzig, Bland and steepest-edge pricing |
| `rsm/core.py` | one phase of the revised simplex method, with exact cycle detection |
| `rsm/two_phase.py` | Phase I, removal of artificial variables, redundant-row deletion |
| `rsm/solver.py` | two-phase driver and post-optimal certificates |
| `rsm/certificates.py` | separate check of every certificate |
| `rsm/tableau.py` | full-tableau baseline used in the experiments |
| `examples/` | the 13 special-case problems of the paper |
| `experiments/` | comparison with SciPy/HiGHS, benchmarks, machine-learning LPs, figures |
| `tests/` | `pytest` suite |
| `paper/` | LaTeX sources, figures, generated tables and the PDF |

## Citation

If you use this code, please cite the archived release
([doi:10.5281/zenodo.24659839](https://doi.org/10.5281/zenodo.24659839)) and the preprint
(see `CITATION.cff`).

```bibtex
@misc{elboghdadi2026code,
  author    = {Elboghdadi, Mohammed Ayman},
  title     = {Simplex Bases as Certificates for Every Linear-Programming Outcome:
               code and paper sources, version 1.0.0},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.24659839}
}
```

## License

MIT; see `LICENSE`.
