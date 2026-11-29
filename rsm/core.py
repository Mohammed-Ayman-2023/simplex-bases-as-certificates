"""
core.py -- One phase of the (primal) Revised Simplex Method.

Solves   Min f = c^T x   s.t.  A x = b,  x >= 0
starting from a basic feasible solution given by `fac.basis`.

Each iteration performs exactly the five steps of the revised method:

    1. BTRAN   lambda^T = c_B^T B^{-1}                       (simplex multipliers)
    2. PRICE   r_j = c_j - lambda^T a_j  for non-basic j     (relative cost coefficients)
               optimal if r_j >= 0 for all j; else choose entering q (r_q < 0)
    3. FTRAN   d = B^{-1} a_q                                (entering column)
    4. RATIO   if d <= 0: unbounded; else
               theta = min { x_Bi / d_i : d_i > 0 }  -> leaving position p
    5. UPDATE  x_B <- x_B - theta d,  x_Bp <- theta,  B^{-1} <- E B^{-1}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .basis import BasisFactorization, column
from .pricing import select_entering


@dataclass
class IterationRecord:
    k: int
    basis: List[int]
    x_B: np.ndarray
    f: float
    lam: np.ndarray
    r: dict                       # non-basic j -> r_j
    entering: Optional[int]
    d: Optional[np.ndarray]
    ratios: Optional[np.ndarray]
    leaving: Optional[int]
    theta: Optional[float]
    degenerate: bool
    rule: str
    note: str = ""


@dataclass
class PhaseResult:
    status: str                   # 'optimal' | 'unbounded' | 'cycling' | 'iteration_limit'
    x: np.ndarray                 # full standard-form vector
    f: float
    lam: np.ndarray
    r: np.ndarray                 # relative cost coefficients (0 for basic)
    iterations: int
    degenerate_pivots: int
    history: List[IterationRecord] = field(default_factory=list)
    ray: Optional[np.ndarray] = None
    cycle: Optional[List[List[int]]] = None
    switched_to_bland_at: Optional[int] = None


def simplex_phase(A, b, c, fac: BasisFactorization, rule="dantzig",
                  allowed=None, anticycling="auto", tol=1e-9,
                  max_iter=10_000, record=True) -> PhaseResult:
    m, N = A.shape
    allowed = np.ones(N, dtype=bool) if allowed is None else allowed
    x_B = fac.ftran(b)
    history, visited, order = [], {}, []
    n_degen, it, active_rule, switched = 0, 0, rule, None
    visited[frozenset(fac.basis)] = 0
    order.append(frozenset(fac.basis))

    while True:
        basis = fac.basis
        # 1. BTRAN: simplex multipliers
        lam = fac.btran(c[basis])
        # 2. PRICE: relative cost coefficients of the non-basic columns
        r = c - np.asarray(A.T @ lam).ravel()
        is_nb = allowed.copy(); is_nb[basis] = False
        r[~is_nb] = 0.0
        cand = np.flatnonzero(is_nb & (r < -tol))
        f = float(c[basis] @ x_B)
        rec = dict(k=it, basis=list(basis), x_B=x_B.copy(), f=f, lam=lam.copy(),
                   r={int(j): float(r[j]) for j in np.flatnonzero(is_nb)},
                   rule=active_rule)
        if cand.size == 0:                                   # optimality test
            if record:
                history.append(IterationRecord(**rec, entering=None, d=None,
                               ratios=None, leaving=None, theta=None,
                               degenerate=False, note="optimal"))
            return PhaseResult("optimal", _full_x(N, basis, x_B), f, lam, r,
                               it, n_degen, history,
                               switched_to_bland_at=switched)
        if it >= max_iter:
            return PhaseResult("iteration_limit", _full_x(N, basis, x_B), f,
                               lam, r, it, n_degen, history)
        q = select_entering(active_rule, r, cand, fac, A)
        # 3. FTRAN: representation of the entering column in the basis
        d = fac.ftran(column(A, q))
        # 4. RATIO TEST (minimum ratio, ties -> smallest variable index)
        pos = d > tol
        if not pos.any():                                    # unbounded
            ray = np.zeros(N); ray[basis] = -d; ray[q] = 1.0
            if record:
                history.append(IterationRecord(**rec, entering=q, d=d.copy(),
                               ratios=None, leaving=None, theta=np.inf,
                               degenerate=False, note="unbounded"))
            return PhaseResult("unbounded", _full_x(N, basis, x_B), -np.inf,
                               lam, r, it, n_degen, history, ray=ray)
        ratios = np.full(m, np.inf)
        ratios[pos] = np.maximum(x_B[pos], 0.0) / d[pos]
        theta = ratios.min()
        ties = np.flatnonzero(ratios <= theta + tol * max(1.0, abs(theta)))
        p = int(ties[np.argmin(np.asarray(basis)[ties])])
        degenerate = theta <= tol
        n_degen += int(degenerate)
        if record:
            history.append(IterationRecord(**rec, entering=q, d=d.copy(),
                           ratios=ratios.copy(), leaving=basis[p],
                           theta=float(theta), degenerate=bool(degenerate)))
        # 5. UPDATE primal values and the basis inverse
        x_B = x_B - theta * d
        x_B[p] = theta
        if fac.update(p, d, q):          # re-inversion happened: recompute x_B
            x_B = fac.ftran(b)
        it += 1
        # ---- cycling detection / prevention --------------------------------
        key = frozenset(fac.basis)
        if key in visited:
            if anticycling == "none":
                start = visited[key]
                return PhaseResult("cycling", _full_x(N, fac.basis, x_B),
                                   float(c[fac.basis] @ x_B), lam, r, it,
                                   n_degen, history,
                                   cycle=[sorted(s) for s in order[start:]])
            if active_rule != "bland":
                active_rule, switched = "bland", it
        else:
            visited[key] = len(order)
            order.append(key)


def _full_x(N, basis, x_B):
    x = np.zeros(N)
    x[basis] = np.where(np.abs(x_B) < 1e-12, 0.0, x_B)
    return x
