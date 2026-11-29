"""
plot_geometry.py -- Geometric pictures of two-variable examples:
the simplex path (vertex to adjacent vertex) and the special cases.
Writes report/figures/fig_geometry.pdf
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))
sys.path.insert(0, HERE)

import plotstyle as ps          # noqa: E402
from plotstyle import plt       # noqa: E402
from problems import get        # noqa: E402
from rsm import solve           # noqa: E402

FIG = os.environ.get("RSM_FIG", os.path.join(HERE, "..", "paper", "figures"))
os.makedirs(FIG, exist_ok=True)


def path(p, rule):
    res = solve(p, rule=rule)
    pts = []
    for ph in (res.phase1.phase if res.phase1 else None, res.phase2):
        if ph is None:
            continue
        for rec in ph.history:
            x = np.zeros(res.sf.N); x[rec.basis] = rec.x_B
            pts.append(res.sf.recover_x(x))
    return np.array(pts), res


def region(ax, p, lim):
    g = np.linspace(-0.0, lim[0], 500)
    h = np.linspace(-0.0, lim[1], 500)
    X, Y = np.meshgrid(g, h)
    ok = np.ones_like(X, dtype=bool)
    for a, b, s in zip(p.A, p.b, p.senses):
        v = a[0] * X + a[1] * Y
        ok &= (v <= b + 1e-9) if s == "<=" else (v >= b - 1e-9) if s == ">=" else np.isclose(v, b)
    ax.contourf(X, Y, ok.astype(float), levels=[0.5, 1.5], colors=[ps.SERIES[0]], alpha=0.15)
    for a, b, s in zip(p.A, p.b, p.senses):
        if abs(a[1]) > 1e-12:
            ax.plot(g, (b - a[0] * g) / a[1], color=ps.TEXT2, lw=0.9)
        else:
            ax.axvline(b / a[0], color=ps.TEXT2, lw=0.9)
    ax.set_xlim(0, lim[0]); ax.set_ylim(0, lim[1])
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")


def objective_line(ax, c, value, lim, **kw):
    g = np.linspace(0, lim[0], 10)
    ax.plot(g, (value - c[0] * g) / c[1], ls="--", lw=1.4, color=ps.TEXT, **kw)


def main():
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 6.0))
    # (a) R1: simplex paths under two pricing rules
    p = get("R1")["problem"]; lim = (6.5, 9.5)
    ax = axs[0, 0]; region(ax, p, lim)
    for rule, name, off in (("dantzig", "Dantzig", 0.0), ("bland", "Bland", 0.0)):
        pts, res = path(p, rule)
        ax.plot(pts[:, 0] + off, pts[:, 1] + off, "-o", color=ps.COLOR[name],
                label=f"{name}: {len(pts) - 1} pivots", ms=6, mec=ps.SURF, mew=1.5)
    objective_line(ax, p.c, 36, lim)
    ax.annotate("$\\mathbf{x}^*=(2,6)$, $z^*=36$", (2, 6), (0.25, 8.4),
                arrowprops=dict(arrowstyle="->", color=ps.TEXT2))
    ax.set_title("(a) R1: simplex paths along edges")
    ax.legend(loc="upper right", frameon=True, facecolor=ps.SURF, edgecolor=ps.GRID)

    # (b) S3: alternative optima
    p = get("S3")["problem"]; lim = (5.5, 4.5)
    ax = axs[0, 1]; region(ax, p, lim)
    res = solve(p)
    ax.plot([res.x[0], res.alt_x[0]], [res.x[1], res.alt_x[1]], color=ps.SERIES[1],
            lw=4, solid_capstyle="round", label="optimal edge ($z^*=10$)")
    ax.plot(*res.x, "o", color=ps.SERIES[0], ms=7, mec=ps.SURF, mew=1.5,
            label="RSM optimum (%g, %g)" % tuple(res.x))
    ax.plot(*res.alt_x, "s", color=ps.SERIES[2], ms=7, mec=ps.SURF, mew=1.5,
            label="alternative BFS (%g, %g)" % tuple(res.alt_x))
    ax.set_title("(b) S3: alternative optima ($r_j=0$)")
    ax.legend(loc="upper right", frameon=True, facecolor=ps.SURF, edgecolor=ps.GRID)

    # (c) S4: unbounded
    p = get("S4")["problem"]; lim = (30, 30)
    ax = axs[1, 0]; region(ax, p, lim)
    res = solve(p)
    x0, d = res.x, res.unbounded_ray
    ax.annotate("", xy=x0 + 18 * d, xytext=x0,
                arrowprops=dict(arrowstyle="-|>", color=ps.SERIES[1], lw=2.2))
    ax.plot(*x0, "o", color=ps.SERIES[0], ms=7, mec=ps.SURF, mew=1.5)
    ax.text(x0[0] - 10.5, x0[1] + 11, "ray $\\mathbf{x}+t\\mathbf{d}$,\n$\\mathbf{d}=(0,1)$,"
            " $z\\to\\infty$", color=ps.TEXT)
    ax.set_title("(c) S4: unbounded objective ($\\mathbf{d}\\leq 0$ test)")

    # (d) S5: infeasible
    p = get("S5")["problem"]; lim = (5, 5)
    ax = axs[1, 1]; region(ax, p, lim)
    g = np.linspace(0, lim[0], 200)
    ax.fill_between(g, 0, np.clip(2 - 2 * g, 0, None), color=ps.SERIES[0], alpha=0.2,
                    label="$2x_1+x_2\\leq 2$")
    ax.fill_between(g, np.clip((12 - 3 * g) / 4, 0, None), lim[1], color=ps.SERIES[1],
                    alpha=0.2, label="$3x_1+4x_2\\geq 12$")
    ax.set_title("(d) S5: infeasible (Phase I $w^*=4>0$)"); ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_geometry.pdf")); plt.close(fig)


if __name__ == "__main__":
    main()
