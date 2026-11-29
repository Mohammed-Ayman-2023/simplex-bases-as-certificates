"""
certificate_study.py -- E8: are the returned certificates valid on random LPs?

Three random families, 50 instances each over m in {10, 20, 40, 60, 80}:
    feasible-bounded : general mixed-sense LPs (optimal)
    infeasible       : random rows + a hidden contradiction
                       (sum x <= 1 and a^T x >= max(a) + 1 with a > 0)
    sign-indefinite  : Max c^T x, A x <= b with Gaussian A and c, b > 0
                       (mostly unbounded; whatever HiGHS says is the reference)
For every instance we compare the status with HiGHS and verify the certificate
independently (rsm.certificates.verify).  Writes report/generated/certificates.json
and the LaTeX table tab_certs.tex.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from compare_scipy import STATUS, to_scipy       # noqa: E402
from generators import random_general_lp         # noqa: E402
from rsm import LPProblem, solve                  # noqa: E402
from rsm.certificates import verify               # noqa: E402

OUT = os.environ.get("RSM_OUT", os.path.join(HERE, "..", "paper", "generated"))
os.makedirs(OUT, exist_ok=True)
SIZES = [10, 20, 40, 60, 80]


def infeasible_lp(m, n, seed):
    rng = np.random.default_rng(seed)
    base = random_general_lp(m - 2, n, seed=seed)
    a = rng.uniform(0.5, 1.5, n)
    A = np.vstack([base.A, np.ones(n), a])
    b = np.concatenate([base.b, [1.0], [a.max() + 1.0]])
    perm = rng.permutation(m)                    # hide the contradiction
    senses = list(base.senses) + ["<=", ">="]
    return LPProblem(base.c, A[perm], b[perm], [senses[i] for i in perm],
                     objective="min", name="infeas")


def indefinite_lp(m, n, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(m, n))
    return LPProblem(rng.normal(size=n), A, rng.uniform(1, 2, m), ["<="] * m,
                     objective="max", name="indef")


def run_family(name, gen):
    rows = []
    for i in range(50):
        m = SIZES[i % len(SIZES)]
        p = gen(m, 2 * m, 1000 + i)
        kw, s, _ = to_scipy(p)
        ref = linprog(method="highs", **kw)
        t = time.perf_counter()
        res = solve(p, record=False)
        t_solve = time.perf_counter() - t
        t = time.perf_counter()
        cert = verify(res)
        t_cert = time.perf_counter() - t
        rows.append(dict(m=m, status=res.status, ref=STATUS.get(ref.status, "?"),
                         cert=cert, t_solve=t_solve, t_cert=t_cert,
                         obj_err=(abs(res.objective - s * ref.fun) / max(1, abs(ref.fun))
                                  if res.status == "optimal" and ref.status == 0 else None)))
    return rows


def main():
    data = {"feasible": run_family("feasible", lambda m, n, s: random_general_lp(m, n, s)),
            "infeasible": run_family("infeasible", infeasible_lp),
            "indefinite": run_family("indefinite", indefinite_lp)}
    lines = []
    for fam, rows in data.items():
        for st in ("optimal", "infeasible", "unbounded"):
            rr = [r for r in rows if r["status"] == st]
            if not rr:
                continue
            agree = sum(r["status"] == r["ref"] for r in rr)
            if st == "optimal":
                res = max(max(r["cert"]["primal"], r["cert"]["dual"]) for r in rr)
                gap = max(r["cert"]["gap"] for r in rr)
                cert = "$\\mathbf x^*$, $\\boldsymbol\\lambda$"
                tail = f"{res:.0e} & {gap:.0e} & {max(r['obj_err'] for r in rr if r['obj_err'] is not None):.0e}"
            elif st == "infeasible":
                res = max(r["cert"]["farkas_dual"] for r in rr)
                val = min(r["cert"]["farkas_value"] for r in rr)
                cert = "Farkas $\\boldsymbol\\lambda$"
                tail = f"{res:.0e} & $\\min\\bb\\T\\boldsymbol\\lambda={val:.2f}$ & --"
            else:
                res = max(r["cert"]["ray"] for r in rr)
                val = max(r["cert"]["ray_cost"] for r in rr)
                cert = "ray $\\boldsymbol\\delta$"
                tail = f"{res:.0e} & $\\max\\cc\\T\\boldsymbol\\delta={val:.2f}$ & --"
            share = 100 * np.mean([r["t_cert"] / r["t_solve"] for r in rr])
            lines.append(f"{fam} & {st} & {len(rr)} & {agree}/{len(rr)} & {cert} & "
                         f"{tail} & {share:.1f}\\% \\\\")
            print(fam, st, len(rr), agree, tail, f"{share:.2f}%")
    tex = ("\\begin{tabular}{l l r c l c c c r}\n\\toprule\n"
           "Family & Outcome & \\# & $=$HiGHS & Certificate & max violation & value / gap & "
           "rel.\\ err.\\ $z^*$ & check time \\\\\n\\midrule\n" + "\n".join(lines)
           + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(OUT, "tab_certs.tex"), "w").write(tex)
    json.dump(data, open(os.path.join(OUT, "certificates.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
