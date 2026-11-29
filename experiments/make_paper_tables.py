"""
make_paper_tables.py -- Compact tables for the preprint (../paper):
tab_main.tex: catalogue outcome, certificate, independent check, agreement with HiGHS.
"""
import os
import sys

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))
sys.path.insert(0, HERE)

from compare_scipy import STATUS, scipy_shadow_prices, to_scipy   # noqa: E402
from problems import CATALOGUE                                      # noqa: E402
from rsm import solve                                               # noqa: E402
from rsm.certificates import verify                                 # noqa: E402
from rsm.latex import fmt, vec                                      # noqa: E402

OUT = os.environ.get("RSM_OUT", os.path.join(HERE, "..", "paper", "generated"))
os.makedirs(OUT, exist_ok=True)
CASE = {"R1": "regular", "R2": "regular", "T1": "two-phase", "T2": "two-phase",
        "T3": "free var., $b_i<0$", "S1": "degenerate", "S2": "cycling",
        "S3": "alt.\\ optima", "S4": "unbounded", "S5": "infeasible",
        "S6": "redundant row", "S7": "unbdd.\\ region", "S8": "optimal ray"}


def e(v):
    return "0" if v == 0 else f"{v:.0e}"


def main():
    lines = []
    for ent in CATALOGUE:
        pid, p = ent["id"], ent["problem"]
        res = solve(p)
        c = verify(res)
        kw, s, ub = to_scipy(p)
        ref = linprog(method="highs", **kw)
        same = "\\checkmark" if STATUS.get(ref.status) == res.status else "\\texttimes"
        if res.status == "optimal":
            z = f"${fmt(res.objective)}$"
            chk = max(c["primal"], c["dual"], c["gap"], c.get("alt", 0), c.get("ray", 0))
            cert = "$\\mathbf x^*,\\boldsymbol\\lambda$"
            if res.alt_x is not None:
                cert += "; vertex $" + vec(res.alt_x) + "$"
            if res.optimal_ray is not None:
                cert += "; ray $" + vec(res.optimal_ray) + "$"
            if res.redundant_rows:
                cert += "; row " + ",".join(str(i + 1) for i in res.redundant_rows) + " removed"
            if res.phase2.switched_to_bland_at is not None:
                cert += f"; cycle at pivot {res.phase2.switched_to_bland_at}"
            dz = abs(res.objective - s * ref.fun)
            dx = float(np.max(np.abs(ref.x - res.x)))
            dy = float(np.max(np.abs(scipy_shadow_prices(p, ref, s, ub) - res.shadow_prices)))
            agree = f"{e(dz)} & {e(dx)} & " + (f"{dy:.1f}$^\\ddagger$" if dy > 1e-6 else e(dy))
        elif res.status == "unbounded":
            z = "$+\\infty$"
            chk = c["ray"]
            cert = "ray $" + vec(res.unbounded_ray) + f"$, $\\cc\\T\\boldsymbol\\delta={fmt(c['ray_cost'])}$"
            agree = "-- & -- & --"
        else:
            z = "--"
            chk = c["farkas_dual"]
            cert = f"Farkas $\\boldsymbol\\lambda$, $\\bb\\T\\boldsymbol\\lambda={fmt(c['farkas_value'])}$"
            agree = "-- & -- & --"
        lines.append(f"{pid} & {CASE[pid]} & {res.status} & {z} & {cert} & {e(chk)} & "
                     f"{same} & {agree} \\\\")
    tex = ("\\begin{tabular}{@{}l l l r l c c c c c@{}}\n\\toprule\n"
           " & & & & & check & \\multicolumn{4}{c}{agreement with HiGHS} \\\\\n"
           "\\cmidrule(l){7-10}\n"
           "ID & Case & Status & $z^*$ & Certificate returned & viol. & status & "
           "$|\\Delta z^*|$ & $\\|\\Delta\\mathbf x^*\\|_\\infty$ & "
           "$\\|\\Delta\\mathbf y^*\\|_\\infty$ \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(OUT, "tab_main.tex"), "w").write(tex)
    print(tex)


if __name__ == "__main__":
    main()
