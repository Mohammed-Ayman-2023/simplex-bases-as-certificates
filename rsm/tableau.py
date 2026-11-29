"""
tableau.py -- Baseline: the ordinary (full-tableau) simplex method.

Used only as a reference point in the experiments.  Each pivot updates the
whole (m+1) x (N+1) tableau, i.e. Theta(m N) work per iteration regardless of
how many columns are actually needed.  Handles problems whose standard form
has a slack basis (all constraints '<=' with b >= 0).
"""
from __future__ import annotations

import numpy as np

from .problem import LPProblem, to_standard_form


def tableau_simplex(problem: LPProblem, tol=1e-9, max_iter=10_000):
    sf = to_standard_form(problem)
    if sf.artificial:
        raise ValueError("baseline tableau solver needs a slack starting basis")
    m, N = sf.A.shape
    T = np.zeros((m + 1, N + 1))
    T[:m, :N] = sf.A
    T[:m, N] = sf.b
    T[m, :N] = sf.c                      # bottom row: relative cost coefficients
    basis = list(sf.initial_basis)
    it = 0
    while it < max_iter:
        r = T[m, :N]
        q = int(np.argmin(r))
        if r[q] >= -tol:
            x = np.zeros(N); x[basis] = T[:m, N]
            return dict(status="optimal", x=sf.recover_x(x),
                        objective=sf.obj_sign * (-T[m, N]), iterations=it)
        col = T[:m, q]
        pos = col > tol
        if not pos.any():
            return dict(status="unbounded", iterations=it)
        ratios = np.full(m, np.inf)
        ratios[pos] = T[:m, N][pos] / col[pos]
        p = int(np.argmin(ratios))
        T[p] /= T[p, q]                               # pivot on (p, q):
        T -= np.outer(T[:, q], T[p]) * (np.arange(m + 1) != p)[:, None]
        basis[p] = q
        it += 1
    return dict(status="iteration_limit", iterations=it)
