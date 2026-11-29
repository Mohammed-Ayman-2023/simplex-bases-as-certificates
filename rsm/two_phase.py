"""
two_phase.py -- Phase I of the two-phase revised simplex method.

Phase I problem (artificial variables continue the x-numbering):

    Min w = sum_{k in Art} x_k     s.t.  A x = b,  x >= 0

starting from the basis made of slack and artificial columns.

Outcomes
    w* > 0            -> the original LP is INFEASIBLE.
    w* = 0, no artificial basic            -> start Phase II directly.
    w* = 0, artificial basic at zero level -> try to pivot it out with any
        non-artificial column j whose entry  (B^{-1} a_j)_p  is non-zero
        (a degenerate pivot, x does not change).  If every such entry is
        zero, row p of B^{-1}A vanishes on the original columns.  With
        rho^T = e_p^T B^{-1} we then have rho^T A_orig = 0 and rho_i = 1 for
        the row i that owns the artificial, so constraint i is a linear
        combination of the others: it is REDUNDANT and is deleted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from .basis import BasisFactorization
from .core import PhaseResult, simplex_phase


@dataclass
class PhaseOneOutcome:
    feasible: bool
    w_star: float
    phase: PhaseResult
    basis: List[int]                 # basis after drive-out (column indices of A)
    keep_rows: np.ndarray            # rows of A that survive
    redundant_rows: List[int] = field(default_factory=list)
    driven_out: List[tuple] = field(default_factory=list)   # (artificial, entering)


def phase_one(sf, rule="dantzig", basis_method="lu", anticycling="auto",
              tol=1e-9, feas_tol=1e-7, max_iter=10_000, record=True,
              refactor_every=50) -> PhaseOneOutcome:
    A, b = sf.A, sf.b
    m, N = A.shape
    art = np.zeros(N, dtype=bool); art[sf.artificial] = True
    c1 = art.astype(float)                       # Min w = sum of artificials
    fac = BasisFactorization(A, sf.initial_basis, basis_method, refactor_every)
    res = simplex_phase(A, b, c1, fac, rule=rule, anticycling=anticycling,
                        tol=tol, max_iter=max_iter, record=record)
    w_star = float(res.f)
    if res.status != "optimal" or \
            w_star > feas_tol * max(1.0, np.abs(b).max(initial=0.0)):
        return PhaseOneOutcome(False, w_star, res, list(fac.basis), np.arange(m))

    # ---- drive artificial variables out of the basis ---------------------
    rows = np.arange(m)                 # original indices of the working rows
    basis = list(fac.basis)
    redundant, driven = [], []
    while True:
        p_list = [p for p, j in enumerate(basis) if art[j]]
        if not p_list:
            break
        p = p_list[0]
        A_w = A[rows]
        e_p = np.zeros(len(rows)); e_p[p] = 1.0
        alpha = fac.btran(e_p) @ A_w             # row p of B^{-1} A
        nb = ~art.copy(); nb[basis] = False
        cand = np.flatnonzero(nb & (np.abs(alpha) > 1e3 * tol))
        if cand.size:                            # degenerate pivot (x_Bp = 0)
            q = int(cand[np.argmax(np.abs(alpha[cand]))])
            driven.append((basis[p], q))
            fac.update(p, fac.ftran(A_w[:, q]), q)
            basis = list(fac.basis)
        else:                                    # redundant constraint
            i_local = int(np.flatnonzero(A_w[:, basis[p]])[0])
            redundant.append(int(rows[i_local]))
            rows = np.delete(rows, i_local)
            basis = [j for k, j in enumerate(basis) if k != p]
            fac = BasisFactorization(A[rows], basis, basis_method,
                                     refactor_every)
            basis = list(fac.basis)
    return PhaseOneOutcome(True, w_star, res, basis, rows, redundant, driven)
