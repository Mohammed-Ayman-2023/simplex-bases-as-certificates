"""
benchmark.py -- Numerical experiments of Section 6 of the report.

    E1  scaling with problem size        (packing LPs, n = 2m)
    E2  wide problems n >> m              (packing LPs, m fixed)
    E3  general LPs needing Phase I       (mixed <=, >=, = rows)
    E4  pricing rules                     (Dantzig / Bland / steepest edge)
    E5  re-inversion frequency            (accuracy vs. time trade-off)
    E6  Klee-Minty cubes                  (worst case of Dantzig's rule)

All results -> report/generated/benchmark.json   (plots: make_figures.py)
Usage:  python experiments/benchmark.py [--quick]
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

from compare_scipy import to_scipy                                    # noqa: E402
from generators import klee_minty, random_general_lp, random_packing_lp  # noqa: E402
from rsm import solve, tableau_simplex, to_standard_form              # noqa: E402

OUT = os.environ.get("RSM_OUT", os.path.join(HERE, "..", "paper", "generated"))
os.makedirs(OUT, exist_ok=True)
QUICK = "--quick" in sys.argv


def clock(fn, reps=1):
    best, out = np.inf, None
    for _ in range(reps):
        t = time.perf_counter(); out = fn(); best = min(best, time.perf_counter() - t)
    return out, best


def highs(p, method="highs-ds", presolve=True):
    kw, s, _ = to_scipy(p)
    r, t = clock(lambda: linprog(method=method, options=dict(presolve=presolve), **kw))
    return dict(obj=s * r.fun if r.status == 0 else None, it=int(r.nit),
                time=t, status=int(r.status))


def residual(p, x):
    """max violation of the ORIGINAL constraints and bounds."""
    ax = p.A @ x
    v = 0.0
    for a, bi, s in zip(ax, p.b, p.senses):
        v = max(v, abs(a - bi) if s == "=" else max(0.0, (a - bi) if s == "<=" else (bi - a)))
    return max(v, float(np.max(np.maximum(0, -x[~p.free]), initial=0.0)))


def e1_scaling():
    sizes = [25, 50, 100, 200] if QUICK else [25, 50, 100, 200, 400]
    seeds = range(2 if QUICK else 3)
    res = []
    for m in sizes:
        for sd in seeds:
            p = random_packing_lp(m, 2 * m, seed=sd)
            row = dict(m=m, n=2 * m, seed=sd)
            ref = highs(p, "highs")
            for bm in ("explicit", "pfi", "lu"):
                r, t = clock(lambda: solve(p, basis_method=bm, record=False))
                row[bm] = dict(time=t, it=r.iterations,
                               err=abs(r.objective - ref["obj"]) / max(1, abs(ref["obj"])))
            r, t = clock(lambda: tableau_simplex(p))
            row["tableau"] = dict(time=t, it=r["iterations"],
                                  err=abs(r["objective"] - ref["obj"]) / max(1, abs(ref["obj"])))
            for meth in ("highs-ds", "highs-ipm"):
                row[meth] = highs(p, meth)
            row["highs"] = ref
            res.append(row)
            print("E1", m, sd, {k: round(v["time"], 4) for k, v in row.items()
                                if isinstance(v, dict)})
    return res


def e2_wide():
    m = 50
    ns = [100, 200, 400, 800, 1600] if QUICK else [100, 200, 400, 800, 1600, 3200]
    res = []
    for n in ns:
        p = random_packing_lp(m, n, seed=7)
        row = dict(m=m, n=n)
        r, t = clock(lambda: solve(p, basis_method="lu", record=False), 2)
        row["lu"] = dict(time=t, it=r.iterations, per_it=t / max(1, r.iterations))
        r, t = clock(lambda: tableau_simplex(p), 2)
        row["tableau"] = dict(time=t, it=r["iterations"], per_it=t / max(1, r["iterations"]))
        row["highs-ds"] = highs(p, "highs-ds")
        res.append(row)
        print("E2", n, row["lu"], row["tableau"])
    return res


def e3_general():
    sizes = [20, 40, 80] if QUICK else [20, 40, 80, 160]
    res = []
    for m in sizes:
        for sd in range(3):
            p = random_general_lp(m, 2 * m, seed=sd)
            r, t = clock(lambda: solve(p, basis_method="lu", record=False))
            ref = highs(p, "highs")
            res.append(dict(m=m, n=2 * m, seed=sd, status=r.status, time=t,
                            it1=r.iterations_phase1, it2=r.iterations_phase2,
                            obj=r.objective, ref=ref["obj"], ref_time=ref["time"],
                            ref_it=highs(p, "highs-ds")["it"],
                            rel_err=abs(r.objective - ref["obj"]) / max(1, abs(ref["obj"])),
                            resid=residual(p, r.x)))
            print("E3", res[-1])
    return res


def e4_pricing():
    cases = [("packing", random_packing_lp, 100), ("general", random_general_lp, 40),
             ("general", random_general_lp, 80)]
    res = []
    for kind, gen, m in cases:
        for sd in range(3):
            p = gen(m, 2 * m, seed=sd)
            row = dict(kind=kind, m=m, n=2 * m, seed=sd)
            for rule in ("dantzig", "bland", "steepest_edge"):
                r, t = clock(lambda: solve(p, rule=rule, record=False))
                row[rule] = dict(it=r.iterations, time=t, obj=r.objective)
            res.append(row)
            print("E4", row)
    return res


def e5_refactor():
    p = random_general_lp(120, 240, seed=3)
    ref = highs(p, "highs")["obj"]
    freqs = [1, 2, 5, 10, 20, 50, 100, 200, 10**9]
    res = []
    for bm in ("pfi", "lu", "explicit"):
        for k in freqs:
            r, t = clock(lambda: solve(p, basis_method=bm, refactor_every=k,
                                       record=False))
            res.append(dict(method=bm, k=k, time=t, it=r.iterations,
                            rel_err=abs(r.objective - ref) / abs(ref),
                            resid=residual(p, r.x), status=r.status))
            print("E5", res[-1])
    return res


def e6_klee_minty():
    res = []
    for n in range(2, 11 if QUICK else 13):
        p = klee_minty(n)
        row = dict(n=n)
        for rule in ("dantzig", "bland", "steepest_edge"):
            r, t = clock(lambda: solve(p, rule=rule, record=False, max_iter=100000))
            row[rule] = dict(it=r.iterations, time=t, obj=r.objective)
        row["highs-ds"] = highs(p, "highs-ds")
        row["highs-ds-nopre"] = highs(p, "highs-ds", presolve=False)
        row["highs-ipm"] = highs(p, "highs-ipm")
        res.append(row)
        print("E6", n, {k: v["it"] for k, v in row.items() if isinstance(v, dict)})
    return res


def e7_sparse():
    """Sparse constraint matrices: the revised method touches only B (m x m)
    and the non-zeros of A, while the tableau is dense m x (n+m)."""
    import scipy.sparse as sps
    from rsm import BasisFactorization, simplex_phase
    sizes = [100, 200] if QUICK else [100, 200, 400]
    res = []
    for m in sizes:
        p = random_packing_lp(m, 5 * m, seed=11, density=0.02)
        sf = to_standard_form(p)
        A_sp = sps.csc_matrix(sf.A)

        def run_sparse():
            fac = BasisFactorization(A_sp, sf.initial_basis, "lu", 50)
            return simplex_phase(A_sp, sf.b, sf.c, fac, record=False,
                                 max_iter=100_000)
        r, t = clock(run_sparse)
        rt, tt = clock(lambda: tableau_simplex(p, max_iter=100_000))
        ref = highs(p, "highs-ds")
        row = dict(m=m, n=5 * m, nnz=int(A_sp.nnz),
                   rsm_sparse=dict(time=t, it=r.iterations, obj=-r.f,
                                   status=r.status),
                   tableau=dict(time=tt, it=rt["iterations"],
                                obj=rt.get("objective"), status=rt["status"]),
                   highs_ds=ref)
        res.append(row)
        print("E7", m, row)
    return res


def main():
    data = dict(E1=e1_scaling(), E2=e2_wide(), E3=e3_general(),
                E4=e4_pricing(), E5=e5_refactor(), E6=e6_klee_minty(),
                E7=e7_sparse())
    with open(os.path.join(OUT, "benchmark.json"), "w") as fh:
        json.dump(data, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
