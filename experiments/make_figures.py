"""
make_figures.py -- Figures and LaTeX tables from report/generated/benchmark.json
and ml_apps.json (run benchmark.py and ml_applications.py first).
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plotstyle as ps      # noqa: E402
from plotstyle import plt   # noqa: E402

GEN = os.environ.get("RSM_OUT", os.path.join(HERE, "..", "paper", "generated"))
os.makedirs(GEN, exist_ok=True)
FIG = os.environ.get("RSM_FIG", os.path.join(HERE, "..", "paper", "figures"))
os.makedirs(FIG, exist_ok=True)
D = json.load(open(os.path.join(GEN, "benchmark.json")))
ML = json.load(open(os.path.join(GEN, "ml_apps.json")))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name)); plt.close(fig)


def write(name, s):
    open(os.path.join(GEN, name), "w").write(s)


def mean_by(rows, key, field):
    acc = defaultdict(list)
    for r in rows:
        acc[r[key]].append(r[field]["time"] if isinstance(r[field], dict) else r[field])
    xs = sorted(acc)
    return np.array(xs), np.array([np.mean(acc[x]) for x in xs])


# ------------------------------------------------------------------ E1
def fig_scaling():
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
    series = [("lu", "RSM (LU+eta)"), ("explicit", "RSM (explicit $B^{-1}$)"),
              ("pfi", "RSM (PFI)"), ("tableau", "Tableau"),
              ("highs-ds", "HiGHS dual simplex"), ("highs-ipm", "HiGHS IPM")]
    for key, name in series:
        m, t = mean_by(D["E1"], "m", key)
        axs[0].loglog(m, 1e3 * t, "-o", color=ps.COLOR[name], label=name,
                      mec=ps.SURF, mew=1.2)
    ms = sorted({r["m"] for r in D["E1"]})
    axs[0].set_xticks(ms); axs[0].set_xticklabels([str(v) for v in ms])
    axs[0].xaxis.set_minor_formatter(plt.NullFormatter())
    axs[0].set_xlabel("constraints $m$  ($n=2m$, dense)")
    axs[0].set_ylabel("wall-clock time [ms]")
    axs[0].set_title("(a) Run time vs. size")
    for key, name in [("lu", "RSM (LU+eta)"), ("highs-ds", "HiGHS dual simplex")]:
        acc = defaultdict(list)
        for r in D["E1"]:
            acc[r["m"]].append(r[key]["it"])
        m = np.array(sorted(acc)); it = np.array([np.mean(acc[k]) for k in m])
        axs[1].plot(m, it, "-o", color=ps.COLOR[name], label=name, mec=ps.SURF, mew=1.2)
    m = np.array(sorted({r["m"] for r in D["E1"]}))
    axs[1].plot(m, m, ":", color=ps.TEXT2, lw=1.2, label="$m$")
    axs[1].set_xlabel("constraints $m$"); axs[1].set_ylabel("iterations")
    axs[1].set_title("(b) Pivots vs. size")
    axs[1].legend(loc="upper left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3)
    fig.tight_layout()
    save(fig, "fig_scaling.pdf")


# ------------------------------------------------------------------ E6
def fig_klee_minty():
    rows = D["E6"]
    n = np.array([r["n"] for r in rows])
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for key, name in [("dantzig", "Dantzig"), ("bland", "Bland"),
                      ("steepest_edge", "Steepest edge"),
                      ("highs-ds-nopre", "HiGHS (no presolve)")]:
        it = np.array([max(r[key]["it"], 0) for r in rows], dtype=float)
        ax.semilogy(n, np.maximum(it, 0.8), "-o", color=ps.COLOR[name], label=name,
                    mec=ps.SURF, mew=1.2)
    ax.semilogy(n, 2.0 ** n - 1, ":", color=ps.TEXT, lw=1.2, label="$2^n-1$")
    ax.set_xlabel("dimension $n$ of the Klee--Minty cube")
    ax.set_ylabel("pivots (log scale)")
    ax.legend(loc="upper left")
    save(fig, "fig_klee_minty.pdf")


# ------------------------------------------------------------------ E5
def fig_refactor():
    rows = D["E5"]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for meth, name in [("lu", "RSM (LU+eta)"), ("pfi", "RSM (PFI)"),
                       ("explicit", "RSM (explicit $B^{-1}$)")]:
        rr = [r for r in rows if r["method"] == meth]
        k = np.array([r["k"] if r["k"] < 1e8 else 2000 for r in rr], dtype=float)
        axs[0].loglog(k, [r["time"] for r in rr], "-o", color=ps.COLOR[name],
                      label=name, mec=ps.SURF, mew=1.2)
        axs[1].loglog(k, [r["resid"] for r in rr], "-o", color=ps.COLOR[name],
                      label=name, mec=ps.SURF, mew=1.2)
    for ax in axs:
        ax.set_xlabel("re-inversion period $k$ (pivots)")
        ax.set_xticks([1, 10, 100, 2000]); ax.set_xticklabels(["1", "10", "100", "never"])
    axs[0].set_ylabel("time [s]"); axs[0].set_title("(a) Cost of keeping $B^{-1}$")
    axs[1].yaxis.set_minor_formatter(plt.NullFormatter())
    axs[1].set_ylabel(r"$\max$ constraint violation")
    axs[1].set_title("(b) Accuracy of the final solution")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3)
    fig.tight_layout()
    save(fig, "fig_refactor.pdf")


# ------------------------------------------------------------------ E4
def fig_pricing():
    rows = D["E4"]
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        g = f"{r['kind']}\n$m={r['m']}$"
        for rule in ("dantzig", "bland", "steepest_edge"):
            groups[g][rule].append(r[rule]["it"])
    names = list(groups)
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for i, (rule, name) in enumerate([("dantzig", "Dantzig"), ("bland", "Bland"),
                                      ("steepest_edge", "Steepest edge")]):
        vals = [np.mean(groups[g][rule]) for g in names]
        ax.bar(x + (i - 1) * w, vals, w * 0.92, color=ps.COLOR[name], label=name,
               edgecolor=ps.SURF, linewidth=1)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_yscale("log"); ax.set_ylabel("pivots (mean of 3 seeds, log)")
    ax.legend(loc="upper left")
    save(fig, "fig_pricing.pdf")


# ------------------------------------------------------------------ tables
def tables():
    # E3 general LPs
    acc = defaultdict(list)
    for r in D["E3"]:
        acc[r["m"]].append(r)
    lines = []
    for m in sorted(acc):
        rr = acc[m]
        lines.append(
            f"{m} & {2 * m} & {np.mean([r['it1'] for r in rr]):.0f} & "
            f"{np.mean([r['it2'] for r in rr]):.0f} & "
            f"{np.mean([r['ref_it'] for r in rr]):.0f} & "
            f"{max(r['rel_err'] for r in rr):.1e} & {max(r['resid'] for r in rr):.1e} & "
            f"{1e3 * np.mean([r['time'] for r in rr]):.1f} & "
            f"{1e3 * np.mean([r['ref_time'] for r in rr]):.1f} \\\\")
    write("tab_general.tex",
          "\\begin{tabular}{r r r r r c c r r}\n\\toprule\n"
          "$m$ & $n$ & It.\\ I & It.\\ II & HiGHS-ds & rel.\\ err.\\ $z^*$ & "
          "max viol. & RSM [ms] & HiGHS [ms] \\\\\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    # E7 sparse
    lines = []
    for r in D["E7"]:
        rs, tb = r["rsm_sparse"], r["tableau"]
        lines.append(
            f"{r['m']} & {r['n']} & {r['nnz']} & {rs['it']} & "
            f"{1e3 * rs['time'] / rs['it']:.3f} & {1e3 * tb['time'] / tb['it']:.3f} & "
            f"{tb['time'] / rs['time']:.1f}$\\times$ & {rs['time']:.2f} & "
            f"{r['highs_ds']['time']:.3f} \\\\")
    write("tab_sparse.tex",
          "\\begin{tabular}{r r r r r r r r r}\n\\toprule\n"
          "$m$ & $n$ & nnz$(A)$ & pivots & RSM ms/it & Tableau ms/it & speed-up & "
          "RSM [s] & HiGHS [s] \\\\\n\\midrule\n" + "\n".join(lines)
          + "\n\\bottomrule\n\\end{tabular}\n")
    # E2 wide
    lines = [f"{r['m']} & {r['n']} & {r['lu']['it']} & {1e3 * r['lu']['per_it']:.3f} & "
             f"{1e3 * r['tableau']['per_it']:.3f} \\\\" for r in D["E2"]]
    write("tab_wide.tex",
          "\\begin{tabular}{r r r r r}\n\\toprule\n$m$ & $n$ & pivots & "
          "RSM ms/it & Tableau ms/it \\\\\n\\midrule\n" + "\n".join(lines)
          + "\n\\bottomrule\n\\end{tabular}\n")
    # Klee-Minty table
    lines = [f"{r['n']} & {2 ** r['n'] - 1} & {r['dantzig']['it']} & {r['bland']['it']} & "
             f"{r['steepest_edge']['it']} & {r['highs-ds-nopre']['it']} & {r['highs-ds']['it']} \\\\"
             for r in D["E6"]]
    write("tab_km.tex",
          "\\begin{tabular}{r r r r r r r}\n\\toprule\n$n$ & $2^n-1$ & Dantzig & Bland & "
          "steepest edge & HiGHS-ds (no presolve) & HiGHS-ds (presolve) \\\\\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    # numbers used in the text
    e1 = {r["m"]: r for r in D["E1"]}
    macros = {}
    big = [r for r in D["E1"] if r["m"] == max(e1)]
    macros["EoneM"] = max(e1)
    macros["EoneLU"] = f"{1e3 * np.mean([r['lu']['time'] for r in big]):.0f}"
    macros["EoneTab"] = f"{1e3 * np.mean([r['tableau']['time'] for r in big]):.0f}"
    macros["EoneHDS"] = f"{1e3 * np.mean([r['highs-ds']['time'] for r in big]):.0f}"
    macros["EoneExp"] = f"{1e3 * np.mean([r['explicit']['time'] for r in big]):.0f}"
    macros["EonePFI"] = f"{1e3 * np.mean([r['pfi']['time'] for r in big]):.0f}"
    macros["EoneMaxErr"] = f"{max(max(r[k]['err'] for k in ('lu', 'pfi', 'explicit', 'tableau')) for r in D['E1']):.0e}"
    e5 = {(r["method"], r["k"]): r for r in D["E5"]}
    macros["EfivePFIone"] = f"{e5[('pfi', 1)]['time']:.1f}"
    macros["EfivePFIbest"] = f"{min(r['time'] for r in D['E5'] if r['method'] == 'pfi'):.2f}"
    macros["EfiveLUbest"] = f"{min(r['time'] for r in D['E5'] if r['method'] == 'lu'):.2f}"
    macros["EfiveLUnever"] = f"{e5[('lu', 10**9)]['time']:.2f}"
    macros["EfiveResLUfifty"] = f"{e5[('lu', 50)]['resid']:.0e}"
    macros["EfiveResLUnever"] = f"{e5[('lu', 10**9)]['resid']:.0e}"
    macros["EfiveIt"] = e5[("lu", 50)]["it"]
    a1, a2, a3 = ML["A1"], ML["A2"], ML["A3"]
    macros.update(
        OTcost=f"{a1['hist']['cost']:.6f}", OTcostH=f"{a1['hist']['cost_highs']:.6f}",
        OTnnz=a1["hist"]["nnz"], OTred=a1["hist"]["redundant"][0] + 1,
        MBn=a1["minibatch"]["n"], MBcost=f"{a1['minibatch']['cost_rsm']:.3f}",
        MBhung=f"{a1['minibatch']['cost_hungarian']:.3f}",
        MBind=f"{a1['minibatch']['cost_independent']:.2f}",
        MBdeg=a1["minibatch"]["degenerate_pivots"], MBit=a1["minibatch"]["iterations"],
        MDPerr=f"{a2['v_err']:.0e}", MDPmass=f"{a2['dual_mass']:.4f}",
        MDPitone=a2["it1"], MDPittwo=a2["it2"], MDPties=a2["tie_states"],
        BPerr=f"{a3['err']:.0e}", BPnnz=a3["nnz"], BPnnzl=a3["nnz_l2"],
        BPitone=a3["it1"], BPittwo=a3["it2"])
    write("macros.tex", "\n".join(
        f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")


if __name__ == "__main__":
    fig_scaling(); fig_klee_minty(); fig_refactor(); fig_pricing(); tables()
    print("figures and tables written")
