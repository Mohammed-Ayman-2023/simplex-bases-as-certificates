"""
problem.py -- Problem description and conversion to standard form.

Notation (follows the Math 303 lecture convention):
    * A maximisation problem  Max z = c^T x  is converted to  Min f = -(c^T x).
    * Standard form:  Min f = c^T x   s.t.  A x = b,  x >= 0,
      with n variables and m constraints, b >= 0.
    * Slack / surplus / artificial variables CONTINUE the x-numbering
      (x_{n+1}, x_{n+2}, ...) instead of being called s_i or A_i.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class LPProblem:
    """A general LP in 'natural' form.

    optimise   c^T x
    subject to a_i^T x  (<= | >= | =)  b_i      i = 1..m
               x_j >= 0   unless free[j] is True (unrestricted in sign)
    """

    c: Sequence[float]
    A: Sequence[Sequence[float]]
    b: Sequence[float]
    senses: Sequence[str]
    objective: str = "min"          # 'min' or 'max'
    free: Optional[Sequence[bool]] = None
    name: str = "LP"

    def __post_init__(self):
        self.c = np.asarray(self.c, dtype=float).ravel()
        self.A = np.atleast_2d(np.asarray(self.A, dtype=float))
        self.b = np.asarray(self.b, dtype=float).ravel()
        self.senses = [s.strip() for s in self.senses]
        m, n = self.A.shape
        if self.c.size != n or self.b.size != m or len(self.senses) != m:
            raise ValueError("inconsistent LP dimensions")
        for s in self.senses:
            if s not in ("<=", ">=", "="):
                raise ValueError(f"unknown constraint sense {s!r}")
        if self.objective not in ("min", "max"):
            raise ValueError("objective must be 'min' or 'max'")
        self.free = (np.zeros(n, dtype=bool) if self.free is None
                     else np.asarray(self.free, dtype=bool))

    @property
    def n(self) -> int:
        return self.A.shape[1]

    @property
    def m(self) -> int:
        return self.A.shape[0]


@dataclass
class StandardForm:
    """Min f = c^T x,  A x = b,  x >= 0,  b >= 0 (after possible row flips)."""

    A: np.ndarray
    b: np.ndarray
    c: np.ndarray
    labels: List[str]                 # 'x1', 'x2', ...  (1-based, lecture style)
    kinds: List[str]                  # 'decision' | 'neg_part' | 'slack' | 'surplus' | 'artificial'
    row_sign: np.ndarray              # +1 or -1: row i of the original was multiplied by row_sign[i]
    row_sense: List[str]              # sense of each row after the flip
    initial_basis: List[int]          # column index basic in each row at start
    artificial: List[int]             # indices of artificial columns
    obj_sign: float                   # +1 for min, -1 for max (f = obj_sign * original objective)
    n_orig: int
    neg_part_of: dict = field(default_factory=dict)   # column -> original variable index

    @property
    def m(self) -> int:
        return self.A.shape[0]

    @property
    def N(self) -> int:
        return self.A.shape[1]

    def recover_x(self, x_std: np.ndarray) -> np.ndarray:
        """Map a standard-form vector back to the original decision variables."""
        x = x_std[: self.n_orig].copy()
        for col, j in self.neg_part_of.items():
            x[j] -= x_std[col]
        return x


def to_standard_form(p: LPProblem) -> StandardForm:
    """Convert an LPProblem to standard form, adding slack, surplus and
    artificial variables (all continuing the x-numbering)."""
    m, n = p.A.shape
    obj_sign = 1.0 if p.objective == "min" else -1.0
    c_dec = obj_sign * p.c                       # Max z  ->  Min f = -z

    # --- 1. make every right-hand side non-negative -----------------------
    A = p.A.copy()
    b = p.b.copy()
    senses = list(p.senses)
    row_sign = np.ones(m)
    flip = {"<=": ">=", ">=": "<=", "=": "="}
    for i in range(m):
        if b[i] < 0:
            A[i] *= -1.0
            b[i] *= -1.0
            row_sign[i] = -1.0
            senses[i] = flip[senses[i]]

    # --- 2. columns: decision vars, negative parts of free vars ------------
    cols = [A[:, j] for j in range(n)]
    costs = list(c_dec)
    kinds = ["decision"] * n
    neg_part_of = {}
    for j in np.flatnonzero(p.free):
        neg_part_of[len(cols)] = int(j)
        cols.append(-A[:, j])
        costs.append(-c_dec[j])
        kinds.append("neg_part")

    # --- 3. slack (<=) and surplus (>=) variables --------------------------
    basis = [-1] * m
    for i in range(m):
        if senses[i] == "<=":
            e = np.zeros(m); e[i] = 1.0
            basis[i] = len(cols)
            cols.append(e); costs.append(0.0); kinds.append("slack")
        elif senses[i] == ">=":
            e = np.zeros(m); e[i] = -1.0
            cols.append(e); costs.append(0.0); kinds.append("surplus")

    # --- 4. artificial variables for rows without an identity column ------
    artificial = []
    for i in range(m):
        if basis[i] == -1:
            e = np.zeros(m); e[i] = 1.0
            basis[i] = len(cols)
            artificial.append(len(cols))
            cols.append(e); costs.append(0.0); kinds.append("artificial")

    A_std = np.column_stack(cols) if cols else np.zeros((m, 0))
    labels = [f"x{k + 1}" for k in range(A_std.shape[1])]
    return StandardForm(A=A_std, b=b, c=np.asarray(costs, dtype=float),
                        labels=labels, kinds=kinds, row_sign=row_sign,
                        row_sense=senses, initial_basis=basis,
                        artificial=artificial, obj_sign=obj_sign,
                        n_orig=n, neg_part_of=neg_part_of)
