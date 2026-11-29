"""
pricing.py -- Rules for choosing the ENTERING variable.

Given the relative cost coefficients  r_j = c_j - lambda^T a_j  of the
non-basic columns, a variable with r_j < 0 can enter (Min problem).

    'dantzig'        most negative r_j                      (Dantzig, 1947)
    'bland'          smallest index j with r_j < 0          (Bland, 1977) -- never cycles
    'steepest_edge'  most negative r_j / ||eta_j||, with
                     ||eta_j||^2 = 1 + ||B^{-1} a_j||^2      (Goldfarb & Reid, 1977)
                     (computed exactly here, i.e. one FTRAN per candidate:
                      a reference implementation, not the recursive update)
"""
from __future__ import annotations

import numpy as np

from .basis import column


def select_entering(rule: str, r: np.ndarray, candidates: np.ndarray,
                    fac=None, A=None) -> int:
    """Return the index of the entering column among `candidates`
    (all of which satisfy r_j < -tol)."""
    if rule == "dantzig":
        # ties broken by the smallest index (np.argmin returns the first)
        return int(candidates[np.argmin(r[candidates])])
    if rule == "bland":
        return int(candidates.min())
    if rule == "steepest_edge":
        best, best_val = -1, np.inf
        for j in candidates:
            d = fac.ftran(column(A, j))
            val = r[j] / np.sqrt(1.0 + d @ d)
            if val < best_val - 1e-15:
                best, best_val = int(j), val
        return best
    raise ValueError(f"unknown pricing rule {rule!r}")
