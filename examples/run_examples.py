"""
run_examples.py -- Solve every catalogue problem with the revised simplex
method and write the LaTeX material used in Section 5 of the report:

    report/generated/sf_<ID>.tex        standard form of the problem
    report/generated/iter_<ID>_p1.tex   Phase I iteration table (if any)
    report/generated/iter_<ID>_p2.tex   Phase II iteration table
    report/generated/summary_examples.tex
    report/generated/S2_cycle.tex       Beale's example: the cycle itself
    report/generated/examples.json      machine-readable results

Usage:  python examples/run_examples.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from problems import CATALOGUE, get                       # noqa: E402
from rsm import solve, to_standard_form                    # noqa: E402
from rsm.latex import fmt, history_table, label, standard_form_latex, vec  # noqa: E402

OUT = os.environ.get("RSM_OUT", os.path.join(HERE, "..", "paper", "generated"))
os.makedirs(OUT, exist_ok=True)


def write(name, text):
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write(text)


def special_flags(res):
    flags = []
    if res.degenerate_pivots:
        flags.append(f"{res.degenerate_pivots} degenerate pivot(s)")
    if res.phase2 is not None and res.phase2.switched_to_bland_at is not None:
        flags.append(f"cycle detected, Bland from it.~{res.phase2.switched_to_bland_at}")
    if res.alternative_optima:
        flags.append("alternative optima" + (" (ray)" if res.optimal_ray is not None else ""))
    if res.redundant_rows:
        flags.append("redundant row " + ",".join(str(i + 1) for i in res.redundant_rows))
    if res.phase1 is not None and res.phase1.driven_out:
        flags.append("artificial driven out")
    if res.degenerate_optimum and res.status == "optimal":
        flags.append("degenerate optimum")
    return "; ".join(flags) if flags else "--"


def main():
    records, summary_rows = {}, []
    for e in CATALOGUE:
        pid, prob = e["id"], e["problem"]
        res = solve(prob, rule="dantzig", basis_method="lu")
        sf = res.sf
        art = set(sf.artificial)
        write(f"sf_{pid}.tex", standard_form_latex(sf))
        if res.phase1 is not None:
            write(f"iter_{pid}_p1.tex", history_table(
                res.phase1.phase.history, sf.labels, art,
                caption=f"Example {pid}, Phase I ($\\text{{Min }} w$, artificial "
                        f"variables marked $^{{a}}$).",
                lab=f"tab:{pid}p1", obj="w"))
        if res.phase2 is not None:
            write(f"iter_{pid}_p2.tex", history_table(
                res.phase2.history, sf.labels, art,
                caption=f"Example {pid}, Phase II ($\\text{{Min }} f$).",
                lab=f"tab:{pid}p2"))
        if res.status == "optimal":
            xs, obj = "$" + vec(res.x) + "$", f"${fmt(res.objective)}$"
        elif res.status == "unbounded":
            xs = "ray $\\mathbf d=" + vec(res.unbounded_ray) + "$"
            obj = "$+\\infty$" if prob.objective == "max" else "$-\\infty$"
        else:
            xs, obj = "--", "--"
        summary_rows.append(
            f"{pid} & {e['category']} & {prob.objective} & {res.status} & {xs} & "
            f"{obj} & {res.iterations_phase1} & {res.iterations_phase2} & "
            f"{special_flags(res)} \\\\")
        records[pid] = dict(
            status=res.status,
            x=None if res.x is None else res.x.tolist(),
            objective=None if res.objective is None or not np.isfinite(res.objective)
            else float(res.objective),
            it1=res.iterations_phase1, it2=res.iterations_phase2,
            degenerate_pivots=res.degenerate_pivots,
            alt=res.alternative_optima,
            alt_x=None if res.alt_x is None else res.alt_x.tolist(),
            optimal_ray=None if res.optimal_ray is None else res.optimal_ray.tolist(),
            redundant=res.redundant_rows,
            shadow=None if res.shadow_prices is None else res.shadow_prices.tolist(),
            ray=None if res.unbounded_ray is None else res.unbounded_ray.tolist(),
            w_star=None if res.phase1 is None else res.phase1.w_star,
            message=res.message)
        print(f"{pid:3s} {res.status:10s} x={res.x} obj={res.objective} "
              f"it=({res.iterations_phase1},{res.iterations_phase2}) "
              f"[{special_flags(res)}]")

    write("summary_examples.tex",
          "\\begin{table}[H]\n\\centering\\scriptsize\n"
          "\\caption{Summary of all examples solved by the revised simplex code "
          "(Dantzig pricing, LU\\,+\\,eta basis, automatic anti-cycling).}"
          "\\label{tab:summary}\n"
          "\\resizebox{\\linewidth}{!}{%\n"
          "\\begin{tabular}{l l c l l r r r l}\n\\toprule\n"
          "ID & Category & Sense & Status & $\\mathbf x^*$ & $z^*$ & "
          "It.\\,I & It.\\,II & Special-case diagnostics \\\\\n\\midrule\n"
          + "\n".join(summary_rows) +
          "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")

    # ---- Beale's example: show the cycle and the Bland run -----------------
    e = get("S2")
    cyc = solve(e["problem"], rule="dantzig", anticycling="none")
    sf = cyc.sf
    write("iter_S2_cycle.tex", history_table(
        cyc.phase2.history, sf.labels, (),
        caption="Beale's example with Dantzig's rule and no anti-cycling: after "
                "six degenerate pivots ($\\theta=0$ marked $^{\\dagger}$) the "
                "initial basis reappears.",
        lab="tab:S2cycle", show_r=False))
    bl = solve(e["problem"], rule="bland")
    write("iter_S2_bland.tex", history_table(
        bl.phase2.history, sf.labels, (),
        caption="Beale's example with Bland's rule from the start.",
        lab="tab:S2bland", show_r=False))
    records["S2_cycle"] = dict(status=cyc.status, it=cyc.iterations,
                               cycle=cyc.phase2.cycle)
    records["S2_bland"] = dict(status=bl.status, it=bl.iterations,
                               x=bl.x.tolist(), objective=bl.objective)
    print("S2 without anti-cycling:", cyc.status, "after", cyc.iterations,
          "pivots; Bland:", bl.status, bl.iterations, "pivots")

    with open(os.path.join(OUT, "examples.json"), "w") as fh:
        json.dump(records, fh, indent=1)


if __name__ == "__main__":
    main()
