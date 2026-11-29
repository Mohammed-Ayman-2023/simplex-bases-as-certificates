"""
ml_applications.py -- Three small machine-learning problems that ARE linear
programs, solved with the revised simplex code and checked independently.

    A1  Discrete optimal transport (Kantorovich LP) and the minibatch OT
        coupling used by OT conditional flow matching (Tong et al., 2024).
    A2  A Markov decision process solved as an LP (Manne, 1960); the
        dual variables are occupancy measures and give the optimal policy.
    A3  Basis pursuit / L1 sparse recovery (Chen, Donoho & Saunders, 1998).

Writes report/generated/ml_apps.json and figures fig_ot.pdf, fig_mdp.pdf, fig_bp.pdf
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import plotstyle as ps                 # noqa: E402
from plotstyle import plt              # noqa: E402
from rsm import LPProblem, solve       # noqa: E402

GEN = os.environ.get("RSM_OUT", os.path.join(HERE, "..", "paper", "generated"))
os.makedirs(GEN, exist_ok=True)
FIG = os.environ.get("RSM_FIG", os.path.join(HERE, "..", "paper", "figures"))
os.makedirs(FIG, exist_ok=True)


# ============================================================ A1: transport
def ot_problem(a, b, C):
    """Kantorovich LP:  Min <C, P>  s.t.  P 1 = a,  P^T 1 = b,  P >= 0.
    Variables P_ij are stacked row-wise (x_{i*nb + j})."""
    na, nb = C.shape
    A = np.zeros((na + nb, na * nb))
    for i in range(na):
        A[i, i * nb:(i + 1) * nb] = 1.0          # row sums  = a_i
    for j in range(nb):
        A[na + j, j::nb] = 1.0                   # col sums  = b_j
    return LPProblem(C.ravel(), A, np.concatenate([a, b]), ["="] * (na + nb),
                     objective="min", name="OT")


def a1_transport(rng):
    out = {}
    # (i) general marginals: 8 x 6 histogram transport
    xs, ys = rng.normal(size=(8, 2)), rng.normal(size=(6, 2)) + [1.5, 0.0]
    a = rng.uniform(1, 2, 8); a /= a.sum()
    b = rng.uniform(1, 2, 6); b /= b.sum()
    C = ((xs[:, None, :] - ys[None, :, :]) ** 2).sum(-1)
    p = ot_problem(a, b, C)
    r = solve(p, record=False)
    ref = linprog(p.c, A_eq=p.A, b_eq=p.b, method="highs")
    P = r.x.reshape(C.shape)
    out["hist"] = dict(cost=r.objective, cost_highs=ref.fun,
                       nnz=int((P > 1e-12).sum()), bound=8 + 6 - 1,
                       redundant=r.redundant_rows, it1=r.iterations_phase1,
                       it2=r.iterations_phase2, degenerate=r.degenerate_pivots,
                       marg_err=float(max(abs(P.sum(1) - a).max(),
                                          abs(P.sum(0) - b).max())))
    # (ii) minibatch OT coupling for flow matching: Gaussian -> 8 Gaussians
    n = 24
    x0 = rng.normal(size=(n, 2))
    ang = 2 * np.pi * rng.integers(0, 8, n) / 8
    x1 = 4 * np.c_[np.cos(ang), np.sin(ang)] + 0.25 * rng.normal(size=(n, 2))
    C = ((x0[:, None, :] - x1[None, :, :]) ** 2).sum(-1)
    w = np.full(n, 1.0 / n)
    r = solve(ot_problem(w, w, C), record=False)
    P = r.x.reshape(n, n)
    perm = P.argmax(1)
    row, col = linear_sum_assignment(C)          # Hungarian algorithm check
    is_perm = bool(np.allclose(np.sort(P.ravel())[-n:], 1.0 / n)
                   and (P > 1e-12).sum() == n)
    out["minibatch"] = dict(n=n, cost_rsm=r.objective,
                            cost_hungarian=float(C[row, col].mean()),
                            cost_independent=float(np.trace(C) / n),
                            is_permutation=is_perm,
                            basic_vars=2 * n - 1, positive_vars=int((P > 1e-12).sum()),
                            degenerate_pivots=r.degenerate_pivots,
                            iterations=r.iterations)

    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0), sharex=True, sharey=True)
    for ax, pairs, title in [
            (axs[0], np.arange(n), f"Independent coupling, cost {np.trace(C)/n:.2f}"),
            (axs[1], perm, f"OT coupling (revised simplex), cost {r.objective:.2f}")]:
        for i in range(n):
            ax.plot([x0[i, 0], x1[pairs[i], 0]], [x0[i, 1], x1[pairs[i], 1]],
                    color=ps.TEXT2, lw=0.7, alpha=0.6, zorder=1)
        ax.scatter(*x0.T, s=22, color=ps.SERIES[0], edgecolor=ps.SURF, lw=1.2,
                   zorder=2, label=r"source $x_0\sim\mathcal{N}(0,I)$")
        ax.scatter(*x1.T, s=22, color=ps.SERIES[1], edgecolor=ps.SURF, lw=1.2,
                   zorder=2, label=r"target $x_1$ (8 Gaussians)")
        ax.set_title(title); ax.set_aspect("equal")
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.08), ncol=2)
    fig.savefig(os.path.join(FIG, "fig_ot.pdf")); plt.close(fig)
    return out


# ============================================================ A2: MDP as LP
def gridworld(size=4, slip=0.2, gamma=0.9):
    """size x size grid; actions U,D,L,R; with prob. 1-slip the intended move
    happens, otherwise the agent stays.  Goal (+1) and trap (-1) absorb."""
    S = size * size
    goal, trap = S - 1, size + 1
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    P = np.zeros((4, S, S))
    r = np.full(S, -0.04); r[goal], r[trap] = 1.0, -1.0
    for s in range(S):
        i, j = divmod(s, size)
        for a, (di, dj) in enumerate(moves):
            if s in (goal, trap):
                P[a, s, s] = 1.0; continue
            ni, nj = min(max(i + di, 0), size - 1), min(max(j + dj, 0), size - 1)
            P[a, s, ni * size + nj] += 1 - slip
            P[a, s, s] += slip
    return P, r, gamma, goal, trap


def mdp_lp(P, r, gamma):
    """Primal LP (Manne 1960):  Min (1/|S|) sum_s V(s)
       s.t.  V(s) - gamma * sum_s' P(s'|s,a) V(s') >= r(s)   for all (s,a),
       V free."""
    nA, S, _ = P.shape
    rows, rhs = [], []
    for s in range(S):
        for a in range(nA):
            row = -gamma * P[a, s].copy(); row[s] += 1.0
            rows.append(row); rhs.append(r[s])
    return LPProblem(np.full(S, 1.0 / S), np.array(rows), np.array(rhs),
                     [">="] * (S * nA), objective="min", free=[True] * S,
                     name="MDP")


def a2_mdp():
    P, rwd, gamma, goal, trap = gridworld()
    nA, S, _ = P.shape
    res = solve(mdp_lp(P, rwd, gamma), record=False)
    V_lp = res.x
    # value iteration as an independent check
    V = np.zeros(S)
    for _ in range(5000):
        Vn = (rwd[None, :] + gamma * P @ V).max(0)
        if np.abs(Vn - V).max() < 1e-13:
            break
        V = Vn
    Q = rwd[None, :] + gamma * P @ V
    pi_vi = Q.argmax(0)
    dual = res.shadow_prices.reshape(S, nA)      # occupancy measures d(s,a)
    pi_lp = dual.argmax(1)
    active = [s for s in range(S) if s not in (goal, trap)]
    # states where several actions are optimal (ties) are excluded from the check
    ties = [s for s in active if np.sort(Q[:, s])[-2] > Q[:, s].max() - 1e-9]
    agree = all(Q[pi_lp[s], s] >= Q[:, s].max() - 1e-9 for s in active)
    out = dict(states=S, actions=nA, gamma=gamma, rows=S * nA,
               it1=res.iterations_phase1, it2=res.iterations_phase2,
               v_err=float(np.abs(V_lp - V).max()), policy_optimal=agree,
               tie_states=len(ties), dual_mass=float(dual.sum()),
               dual_min=float(dual.min()))

    size = int(np.sqrt(S))
    fig, ax = plt.subplots(figsize=(3.1, 3.0))
    im = ax.imshow(V_lp.reshape(size, size), cmap="Blues")
    arrows = {0: (0, -0.3), 1: (0, 0.3), 2: (-0.3, 0), 3: (0.3, 0)}
    for s in active:
        i, j = divmod(s, size)
        dx, dy = arrows[pi_lp[s]]
        ax.annotate("", xy=(j + dx, i + dy), xytext=(j - dx * 0.4, i - dy * 0.4),
                    arrowprops=dict(arrowstyle="->", color=ps.SERIES[1], lw=1.6))
    for s, txt, col in ((goal, "+1", ps.SURF), (trap, "$-1$", ps.TEXT)):
        i, j = divmod(s, size)
        ax.text(j, i, txt, ha="center", va="center", fontsize=10, color=col)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, label=r"$V^*(s)$ from the LP")
    ax.set_title(r"Grid-world: $V^*$ and policy from LP duals")
    fig.savefig(os.path.join(FIG, "fig_mdp.pdf")); plt.close(fig)
    return out


# ============================================================ A3: basis pursuit
def basis_pursuit(Phi, y):
    """Min ||x||_1  s.t.  Phi x = y   as an LP with x = u - v,  u, v >= 0:
       Min 1^T u + 1^T v   s.t.  [Phi, -Phi] [u; v] = y."""
    m, n = Phi.shape
    return LPProblem(np.ones(2 * n), np.hstack([Phi, -Phi]), y, ["="] * m,
                     objective="min", name="BP")


def a3_basis_pursuit(rng):
    m, n, k = 30, 80, 5
    Phi = rng.normal(size=(m, n)) / np.sqrt(m)
    x_true = np.zeros(n)
    supp = rng.choice(n, k, replace=False)
    x_true[supp] = rng.choice([-1, 1], k) * rng.uniform(1, 2, k)
    y = Phi @ x_true
    res = solve(basis_pursuit(Phi, y), record=False)
    x_hat = res.x[:n] - res.x[n:]
    x_ls = np.linalg.pinv(Phi) @ y              # minimum-L2-norm solution
    out = dict(m=m, n=n, k=k, err=float(np.abs(x_hat - x_true).max()),
               nnz=int((np.abs(x_hat) > 1e-8).sum()),
               nnz_l2=int((np.abs(x_ls) > 1e-8).sum()),
               it1=res.iterations_phase1, it2=res.iterations_phase2,
               l1=res.objective, l1_true=float(np.abs(x_true).sum()))

    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    idx = np.arange(n)
    ax.axhline(0, color=ps.TEXT2, lw=0.8)
    ax.vlines(idx, 0, x_ls, color=ps.SERIES[1], lw=1.2, alpha=0.8)
    ax.plot(idx, x_ls, "o", ms=2.5, color=ps.SERIES[1],
            label=r"min $\|x\|_2$ (pseudo-inverse): dense")
    ax.vlines(idx, 0, x_hat, color=ps.SERIES[0], lw=2.0)
    ax.plot(idx[np.abs(x_hat) > 1e-8], x_hat[np.abs(x_hat) > 1e-8], "o", ms=5,
            color=ps.SERIES[0], label=r"min $\|x\|_1$ (revised simplex): basic solution")
    ax.plot(idx[supp], x_true[supp], "x", ms=8, mew=1.6, color=ps.TEXT,
            label=r"true $k=5$-sparse $x$")
    ax.set_xlabel("coordinate $j$"); ax.set_ylabel("$x_j$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=3)
    fig.savefig(os.path.join(FIG, "fig_bp.pdf")); plt.close(fig)
    return out


def main():
    rng = np.random.default_rng(2026)
    data = dict(A1=a1_transport(rng), A2=a2_mdp(), A3=a3_basis_pursuit(rng))
    print(json.dumps(data, indent=1))
    with open(os.path.join(GEN, "ml_apps.json"), "w") as fh:
        json.dump(data, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
