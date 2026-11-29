"""
compare_scipy.py -- Compare the revised simplex code with
scipy.optimize.linprog (HiGHS: 'highs', 'highs-ds' dual simplex,
'highs-ipm' interior point + crossover) on every catalogue example.

Compared quantities: status, optimal objective, primal solution,
shadow prices (dual values), iteration counts and wall-clock time.

Writes report/generated/compare_scipy.tex and compare_scipy.json
"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))

from problems import CATALOGUE      # noqa: E402
from rsm import solve                # noqa: E402

OUT = os.environ.get("RSM_OUT", os.path.join(HERE, "..", "paper", "generated"))
os.makedirs(OUT, exist_ok=True)
STATUS = {0: "optimal", 1: "iteration_limit", 2: "infeasible", 3: "unbounded", 4: "error"}


def to_scipy(p):
    """Translate an LPProblem into linprog's  min c^T x, A_ub x <= b_ub,
    A_eq x = b_eq, bounds  form.  '>=' rows are negated."""
    s = 1.0 if p.objective == "min" else -1.0
    A_ub, b_ub, A_eq, b_eq, ub_sign = [], [], [], [], []
    for a, bi, sense in zip(p.A, p.b, p.senses):
        if sense == "<=":
            A_ub.append(a); b_ub.append(bi); ub_sign.append(1.0)
        elif sense == ">=":
            A_ub.append(-a); b_ub.append(-bi); ub_sign.append(-1.0)
        else:
            A_eq.append(a); b_eq.append(bi)
    bounds = [(None, None) if fr else (0, None) for fr in p.free]
    kw = dict(c=s * p.c, bounds=bounds,
              A_ub=np.array(A_ub) if A_ub else None, b_ub=b_ub or None,
              A_eq=np.array(A_eq) if A_eq else None, b_eq=b_eq or None)
    return kw, s, ub_sign


def scipy_shadow_prices(p, res, s, ub_sign):
    """Shadow prices d(objective)/d(b_i) in the ORIGINAL sense and row order."""
    out, iu, ie = [], 0, 0
    for sense in p.senses:
        if sense == "=":
            out.append(s * res.eqlin.marginals[ie]); ie += 1
        else:
            out.append(s * ub_sign[iu] * res.ineqlin.marginals[iu]); iu += 1
    return np.array(out)


def timed(fn, reps):
    best = np.inf
    for _ in range(reps):
        t = time.perf_counter(); r = fn(); best = min(best, time.perf_counter() - t)
    return r, best


def main(reps=30):
    rows, data = [], {}
    for e in CATALOGUE:
        p, pid = e["problem"], e["id"]
        ours, t_ours = timed(lambda: solve(p, record=False), reps)
        kw, s, ub_sign = to_scipy(p)
        entry = dict(rsm=dict(status=ours.status, it=ours.iterations, time=t_ours,
                              obj=None if ours.status != "optimal" else ours.objective,
                              x=None if ours.x is None else ours.x.tolist()))
        cells = []
        for meth in ("highs", "highs-ds", "highs-ipm"):
            r, t = timed(lambda: linprog(method=meth, **kw), reps)
            st = STATUS.get(r.status, str(r.status))
            obj = s * r.fun if r.status == 0 else None
            d = dict(status=st, it=int(r.nit), time=t, obj=obj,
                     x=None if r.x is None else r.x.tolist())
            if r.status == 0 and ours.status == "optimal":
                d["obj_err"] = abs(obj - ours.objective)
                d["x_err"] = float(np.max(np.abs(r.x - ours.x)))
                d["dual_err"] = float(np.max(np.abs(
                    scipy_shadow_prices(p, r, s, ub_sign) - ours.shadow_prices)))
            entry[meth] = d
            cells.append(d)
        data[pid] = entry
        h = entry["highs"]
        agree = (h["status"] == ours.status)

        def e_(v):
            return "--" if v is None else (f"{v:.1e}" if v > 0 else "0")
        mark = "\\checkmark" if agree else "\\texttimes"
        rows.append(
            f"{pid} & {ours.status} & {h['status']} & {mark} & "
            f"{e_(h.get('obj_err'))} & {e_(h.get('x_err'))} & "
            f"{e_(h.get('dual_err'))} & {ours.iterations} & "
            f"{entry['highs-ds']['it']} & {entry['highs-ipm']['it']} & "
            f"{1e3 * t_ours:.3f} & {1e3 * h['time']:.3f} \\\\")
        print(pid, ours.status, h["status"], h.get("obj_err"), h.get("x_err"),
              h.get("dual_err"), ours.iterations, entry["highs-ds"]["it"],
              f"{1e3*t_ours:.3f}ms vs {1e3*h['time']:.3f}ms")

    tex = ("\\begin{table}[H]\n\\centering\\scriptsize\n"
           "\\caption{Revised simplex code (RSM) versus \\texttt{scipy.optimize.linprog} "
           "(HiGHS) on the catalogue. Errors are $|z^*_{\\text{RSM}}-z^*_{\\text{HiGHS}}|$, "
           "$\\|\\mathbf x_{\\text{RSM}}-\\mathbf x_{\\text{HiGHS}}\\|_\\infty$ and the "
           "same for the shadow prices. Times are the best of "
           f"{reps} runs (ms).}}\\label{{tab:scipy}}\n"
           "\\begin{tabular}{l l l c c c c r r r r r}\n\\toprule\n"
           " & \\multicolumn{3}{c}{Status} & \\multicolumn{3}{c}{Error vs.\\ \\texttt{highs}} & "
           "\\multicolumn{3}{c}{Iterations} & \\multicolumn{2}{c}{Time [ms]} \\\\\n"
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-12}\n"
           "ID & RSM & HiGHS & = & $z^*$ & $\\mathbf x^*$ & $\\mathbf y^*$ & RSM & "
           "\\texttt{ds} & \\texttt{ipm} & RSM & \\texttt{highs} \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    with open(os.path.join(OUT, "compare_scipy.tex"), "w") as fh:
        fh.write(tex)
    with open(os.path.join(OUT, "compare_scipy.json"), "w") as fh:
        json.dump(data, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
