"""rsm -- a didactic yet complete implementation of the Revised Simplex Method.

    from rsm import LPProblem, solve
    p = LPProblem(c=[3, 5], A=[[1, 0], [0, 2], [3, 2]], b=[4, 12, 18],
                  senses=["<=", "<=", "<="], objective="max")
    res = solve(p)            # two-phase, Dantzig pricing, LU + eta file
    print(res.status, res.x, res.objective)
"""
from .problem import LPProblem, StandardForm, to_standard_form
from .basis import BasisFactorization, SingularBasisError
from .core import simplex_phase, PhaseResult, IterationRecord
from .two_phase import phase_one, PhaseOneOutcome
from .solver import solve, SolveResult
from .tableau import tableau_simplex

__all__ = ["LPProblem", "StandardForm", "to_standard_form",
           "BasisFactorization", "SingularBasisError", "simplex_phase",
           "PhaseResult", "IterationRecord", "phase_one", "PhaseOneOutcome",
           "solve", "SolveResult", "tableau_simplex"]
