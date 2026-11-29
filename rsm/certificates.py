"""
certificates.py -- Independent numerical verification of the certificates
returned by `solve`.  Each check uses only the standard-form data (A, b, c)
and the returned vectors, never the solver's internal state, and returns the
largest violation of the defining (in)equalities (0 = exact).

    optimal     : primal  A x = b, x >= 0;   dual  A^T lam <= c;   gap |c^T x - b^T lam|
    infeasible  : Farkas  A^T lam <= 0 (original columns),  b^T lam > 0
    unbounded   : ray     A d = 0, d >= 0,  c^T d < 0
    alternative : second vertex feasible with the same objective
    optimal ray : A d = 0, d >= 0, c^T d = 0
"""
from __future__ import annotations

import numpy as np


def _pos(v):
    return float(np.max(np.maximum(v, 0.0), initial=0.0))


def verify(res, tol=1e-9) -> dict:
    sf = res.sf
    orig = np.array([k != "artificial" for k in sf.kinds])
    A, b, c = sf.A[:, orig], sf.b, sf.c[orig]
    out = dict(status=res.status)
    if res.status == "optimal":
        rows = res.rows
        x = res.x_std[orig]
        out["primal"] = max(float(np.abs(A[rows] @ x - b[rows]).max()), _pos(-x))
        out["dual"] = _pos(A[rows].T @ res.lam - c)            # A^T lam <= c
        out["gap"] = abs(float(c @ x - b[rows] @ res.lam))      # strong duality
        if res.alt_x_std is not None:
            xa = res.alt_x_std[orig]
            out["alt"] = max(float(np.abs(A[rows] @ xa - b[rows]).max()), _pos(-xa),
                             abs(float(c @ xa - c @ x)))
        if res.optimal_ray_std is not None:
            d = res.optimal_ray_std[orig]
            out["ray"] = max(float(np.abs(A[rows] @ d).max()), _pos(-d),
                             abs(float(c @ d)))
    elif res.status == "infeasible":
        lam = res.phase1.phase.lam                               # Phase I multipliers
        out["farkas_dual"] = _pos(A.T @ lam)                     # A^T lam <= 0
        out["farkas_value"] = float(b @ lam)                     # b^T lam = w* > 0
    elif res.status == "unbounded":
        d = res.phase2.ray[orig]
        out["ray"] = max(float(np.abs(A @ d).max()), _pos(-d))   # A d = 0, d >= 0
        out["ray_cost"] = float(c @ d)                           # c^T d < 0
    return out
