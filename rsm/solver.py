"""
solver.py -- High-level driver: standard form -> (Phase I) -> Phase II ->
post-optimal analysis (special cases, duals, alternative optima).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .basis import BasisFactorization
from .core import PhaseResult, simplex_phase
from .problem import LPProblem, StandardForm, to_standard_form
from .two_phase import PhaseOneOutcome, phase_one


@dataclass
class SolveResult:
    status: str                      # optimal | unbounded | infeasible | cycling | iteration_limit
    problem: LPProblem
    sf: StandardForm
    x: Optional[np.ndarray] = None            # original decision variables
    objective: Optional[float] = None         # in the ORIGINAL sense (max or min)
    f: Optional[float] = None                 # standard-form Min f
    x_std: Optional[np.ndarray] = None
    basis: Optional[List[int]] = None
    lam: Optional[np.ndarray] = None          # simplex multipliers of the std. form
    shadow_prices: Optional[np.ndarray] = None   # d(objective)/d(b_i), original rows
    iterations_phase1: int = 0
    iterations_phase2: int = 0
    degenerate_pivots: int = 0
    phase1: Optional[PhaseOneOutcome] = None
    phase2: Optional[PhaseResult] = None
    alternative_optima: bool = False
    alt_x: Optional[np.ndarray] = None
    alt_entering: Optional[int] = None
    optimal_ray: Optional[np.ndarray] = None  # direction of an unbounded optimal face
    optimal_ray_std: Optional[np.ndarray] = None
    alt_x_std: Optional[np.ndarray] = None
    rows: Optional[np.ndarray] = None           # rows kept after redundancy removal
    redundant_rows: List[int] = field(default_factory=list)
    unbounded_ray: Optional[np.ndarray] = None   # in the original variables
    degenerate_optimum: bool = False
    message: str = ""
    time: float = 0.0
    method: str = ""

    @property
    def iterations(self) -> int:
        return self.iterations_phase1 + self.iterations_phase2


def solve(problem: LPProblem, rule="dantzig", basis_method="lu",
          anticycling="auto", tol=1e-9, max_iter=10_000, record=True,
          refactor_every=50) -> SolveResult:
    t0 = time.perf_counter()
    sf = to_standard_form(problem)
    out = SolveResult("unknown", problem, sf,
                      method=f"RSM[{rule},{basis_method}]")
    kw = dict(rule=rule, anticycling=anticycling, tol=tol,
              max_iter=max_iter, record=record)

    # ------------------------------ Phase I --------------------------------
    rows = np.arange(sf.m)
    if sf.artificial:
        p1 = phase_one(sf, basis_method=basis_method,
                       refactor_every=refactor_every, **kw)
        out.phase1 = p1
        out.iterations_phase1 = p1.phase.iterations
        out.degenerate_pivots += p1.phase.degenerate_pivots
        if not p1.feasible:
            out.status = ("infeasible" if p1.phase.status == "optimal"
                          else p1.phase.status)
            out.message = f"Phase I optimum w* = {p1.w_star:.6g} > 0"
            out.time = time.perf_counter() - t0
            return out
        basis, rows = p1.basis, p1.keep_rows
        out.redundant_rows = p1.redundant_rows
    else:
        basis = list(sf.initial_basis)

    # ------------------------------ Phase II -------------------------------
    out.rows = np.asarray(rows)
    A2, b2 = sf.A[rows], sf.b[rows]
    allowed = np.ones(sf.N, dtype=bool); allowed[sf.artificial] = False
    fac = BasisFactorization(A2, basis, basis_method, refactor_every)
    p2 = simplex_phase(A2, b2, sf.c, fac, allowed=allowed, **kw)
    out.phase2 = p2
    out.iterations_phase2 = p2.iterations
    out.degenerate_pivots += p2.degenerate_pivots
    out.status = p2.status
    out.basis = list(fac.basis)
    out.x_std = p2.x
    out.x = sf.recover_x(p2.x)

    if p2.status == "unbounded":
        out.unbounded_ray = sf.recover_x(p2.ray)
        out.objective = -np.inf * sf.obj_sign
        out.message = "objective unbounded along the ray x + t*d, t >= 0"
    elif p2.status == "optimal":
        out.f = p2.f
        out.objective = sf.obj_sign * p2.f
        out.lam = p2.lam
        lam_full = np.zeros(sf.m); lam_full[rows] = p2.lam
        # d f / d b_orig_i = row_sign_i * lambda_i ; objective = obj_sign * f
        out.shadow_prices = sf.obj_sign * sf.row_sign * lam_full
        out.degenerate_optimum = bool(np.any(np.abs(p2.x[out.basis]) <= tol))
        _alternative_optima(out, A2, b2, fac, allowed, p2, tol)
    out.time = time.perf_counter() - t0
    return out


def _alternative_optima(out, A, b, fac, allowed, p2, tol):
    """A non-basic column with r_j = 0 at the optimum signals (possible)
    alternative optima.  Enter it with the usual ratio test to obtain a
    second optimal BFS (or a ray of optimal solutions if d <= 0)."""
    basis = fac.basis
    nb = allowed.copy(); nb[basis] = False
    zero_r = np.flatnonzero(nb & (np.abs(p2.r) <= 1e3 * tol))
    x_B = p2.x[basis]
    for j in zero_r:
        d = fac.ftran(A[:, j])
        pos = d > tol
        if not pos.any():                          # unbounded optimal face
            ray = np.zeros(A.shape[1]); ray[basis] = -d; ray[j] = 1.0
            ray_x = out.sf.recover_x(ray)
            if np.linalg.norm(ray_x) <= 1e3 * tol:
                continue      # x_j^+ and x_j^- of a free variable: same point
            out.alternative_optima, out.alt_entering = True, int(j)
            out.optimal_ray, out.optimal_ray_std = ray_x, ray
            return
        theta = np.min(x_B[pos] / d[pos])
        if theta > tol:                            # a *different* optimal vertex
            x_alt = p2.x.copy()
            x_alt[basis] = x_B - theta * d
            x_alt[j] = theta
            alt = out.sf.recover_x(np.where(np.abs(x_alt) < 1e-12, 0, x_alt))
            if np.linalg.norm(alt - out.x) <= 1e3 * tol:
                continue
            out.alternative_optima, out.alt_entering = True, int(j)
            out.alt_x, out.alt_x_std = alt, x_alt
            return
