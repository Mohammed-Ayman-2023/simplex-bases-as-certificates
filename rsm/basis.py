"""
basis.py -- Representations of the basis inverse B^{-1}.

The revised simplex method never forms the full tableau B^{-1} A.  It only
needs two kinds of solves with the current basis matrix B = A[:, basis]:

    FTRAN  (forward transformation)  d       = B^{-1} a_q      (entering column)
    BTRAN  (backward transformation) lambda^T = c_B^T B^{-1}   (simplex multipliers)

Three classical ways of providing them are implemented:

    'explicit'  -- keep the dense m x m matrix B^{-1}; after each pivot
                   update it by the elementary (eta) matrix E:  B_new^{-1} = E B^{-1}.
                   O(m^2) work per update.  (Dantzig & Orchard-Hays, 1954)
    'pfi'       -- Product Form of the Inverse: B^{-1} = E_k ... E_2 E_1, store
                   only the eta columns; periodically re-invert from scratch.
    'lu'        -- LU factorisation of B at each re-inversion and an eta file
                   for the updates in between ("LU + product-form update"),
                   the scheme used (with Forrest-Tomlin / Bartels-Golub
                   refinements) in production simplex codes.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.linalg import lu_factor, lu_solve


class SingularBasisError(RuntimeError):
    pass


def column(A, j) -> np.ndarray:
    """Dense copy of column j of A (A may be a NumPy array or scipy.sparse)."""
    if sp.issparse(A):
        return A[:, [j]].toarray().ravel()
    return A[:, j]


def submatrix(A, cols) -> np.ndarray:
    """Dense copy of A[:, cols] (the basis matrix B)."""
    B = A[:, cols]
    return B.toarray() if sp.issparse(B) else B


def eta_from_column(d: np.ndarray, r: int) -> np.ndarray:
    """Eta column of the elementary matrix E with  E d = e_r.

    E equals the identity except for column r, which is
        eta_r = 1 / d_r,    eta_i = -d_i / d_r   (i != r).
    """
    eta = -d / d[r]
    eta[r] = 1.0 / d[r]
    return eta


def apply_eta(x: np.ndarray, r: int, eta: np.ndarray) -> np.ndarray:
    """In-place  x <- E x  (FTRAN step)."""
    xr = x[r]
    if xr != 0.0:
        x += eta * xr
        x[r] = eta[r] * xr
    return x


def apply_eta_row(w: np.ndarray, r: int, eta: np.ndarray) -> np.ndarray:
    """In-place  w^T <- w^T E  (BTRAN step): only component r changes."""
    w[r] = w @ eta
    return w


class BasisFactorization:
    """Maintains a representation of B^{-1} for the basis `basis` of A."""

    def __init__(self, A: np.ndarray, basis: List[int], method: str = "lu",
                 refactor_every: int = 50, pivot_tol: float = 1e-11):
        if method not in ("explicit", "pfi", "lu"):
            raise ValueError("method must be 'explicit', 'pfi' or 'lu'")
        self.A = A
        self.m = A.shape[0]
        self.basis = list(basis)
        self.method = method
        self.refactor_every = max(1, int(refactor_every)) if refactor_every else 10**9
        self.pivot_tol = pivot_tol
        self.etas: List[Tuple[int, np.ndarray]] = []
        self.n_updates = 0
        self.n_refactor = 0
        self.max_eta_len = 0
        self.refactor()

    # ------------------------------------------------------------------ #
    def refactor(self) -> None:
        """Re-invert the basis from scratch (discarding the eta file)."""
        self.etas = []
        self.n_updates = 0
        self.n_refactor += 1
        B = submatrix(self.A, self.basis)
        if self.method == "explicit":
            self._lu = lu_factor(B, check_finite=False)
            self._check_lu()
            self.Binv = lu_solve(self._lu, np.eye(self.m), check_finite=False)
        elif self.method == "lu":
            self._lu = lu_factor(B, check_finite=False)
            self._check_lu()
        else:  # 'pfi': build B^{-1} = E_m ... E_1 column by column
            self._pfi_reinvert()

    def _check_lu(self) -> None:
        diag = np.abs(np.diag(self._lu[0]))
        if self.m and diag.min() <= self.pivot_tol * max(1.0, diag.max()):
            raise SingularBasisError("basis matrix is (numerically) singular")

    def _pfi_reinvert(self) -> None:
        """Classical PFI re-inversion: pivot the basic columns into an
        identity one at a time, choosing the largest available pivot
        (partial pivoting) and re-ordering the basis heading accordingly."""
        old = list(self.basis)
        new_basis = [-1] * self.m
        free_rows = np.ones(self.m, dtype=bool)
        for col in old:
            d = self.ftran(column(self.A, col))
            cand = np.where(free_rows, np.abs(d), -1.0)
            r = int(np.argmax(cand))
            if cand[r] <= self.pivot_tol:
                raise SingularBasisError("basis matrix is (numerically) singular")
            self.etas.append((r, eta_from_column(d, r)))
            free_rows[r] = False
            new_basis[r] = col
        self.basis = new_basis
        self.n_updates = 0

    # ------------------------------------------------------------------ #
    def ftran(self, a: np.ndarray) -> np.ndarray:
        """Return B^{-1} a."""
        if self.method == "explicit":
            return self.Binv @ a
        x = (lu_solve(self._lu, a, check_finite=False) if self.method == "lu"
             else np.array(a, dtype=float, copy=True))
        for r, eta in self.etas:
            apply_eta(x, r, eta)
        return x

    def btran(self, c_B: np.ndarray) -> np.ndarray:
        """Return lambda with lambda^T = c_B^T B^{-1}."""
        if self.method == "explicit":
            return c_B @ self.Binv
        w = np.array(c_B, dtype=float, copy=True)
        for r, eta in reversed(self.etas):
            apply_eta_row(w, r, eta)
        if self.method == "lu":
            w = lu_solve(self._lu, w, trans=1, check_finite=False)
        return w

    def update(self, r: int, d: np.ndarray, q: int) -> bool:
        """Basis change: column q enters at position r (d = B^{-1} a_q).

        Returns True if a re-inversion took place (the basis heading may then
        have been re-ordered, so callers must re-read `self.basis`)."""
        if abs(d[r]) <= self.pivot_tol:
            raise SingularBasisError("pivot element too small")
        eta = eta_from_column(d, r)
        self.basis[r] = q
        if self.method == "explicit":
            row_r = self.Binv[r].copy()
            self.Binv += np.outer(eta, row_r)
            self.Binv[r] = eta[r] * row_r
        else:
            self.etas.append((r, eta))
            self.max_eta_len = max(self.max_eta_len, len(self.etas))
        self.n_updates += 1
        if self.n_updates >= self.refactor_every:
            self.refactor()
            return True
        return False
