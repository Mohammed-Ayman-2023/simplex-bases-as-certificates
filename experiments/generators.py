"""
generators.py -- Random and structured LP instances for the experiments.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rsm import LPProblem  # noqa: E402


def random_packing_lp(m, n, seed=0, density=1.0):
    """Max c^T x, A x <= b, x >= 0 with A >= 0, b > 0, c > 0: always feasible
    (x = 0) and bounded (A has no all-zero column).  Slack basis available."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(0.0, 1.0, (m, n))
    if density < 1.0:
        A *= rng.uniform(size=(m, n)) < density
        A[rng.integers(0, m, n), np.arange(n)] += rng.uniform(0.1, 1.0, n)
    b = rng.uniform(0.5, 1.5, m) * A.sum(axis=1) / 2.0
    c = rng.uniform(0.5, 1.5, n)
    return LPProblem(c, A, b, ["<="] * m, objective="max", name=f"pack{m}x{n}")


def random_general_lp(m, n, seed=0):
    """Min c^T x with a mix of <=, >= and = rows built around an interior
    point x0 > 0, so the LP is feasible; c > 0 makes it bounded below.
    Requires Phase I (artificial variables)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(0.0, 1.0, (m, n))
    x0 = rng.uniform(0.5, 1.5, n)
    senses = rng.choice(["<=", ">=", "="], size=m, p=[0.4, 0.4, 0.2]).tolist()
    s = rng.uniform(0.1, 1.0, m)
    b = A @ x0 + np.where(np.array(senses) == "<=", s,
                          np.where(np.array(senses) == ">=", -s, 0.0))
    c = rng.uniform(0.5, 1.5, n)
    return LPProblem(c, A, b, senses, objective="min", name=f"gen{m}x{n}")


def klee_minty(n):
    """Klee-Minty cube (Chvatal's form):
        Max sum_j 2^{n-j} x_j
        s.t. 2 * sum_{j<i} 2^{i-j} x_j + x_i <= 5^i,   i = 1..n,  x >= 0.
    Dantzig's rule started at x = 0 visits all 2^n vertices."""
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            A[i, j] = 2.0 ** (i - j + 1)
        A[i, i] = 1.0
    b = np.array([5.0 ** (i + 1) for i in range(n)])
    c = np.array([2.0 ** (n - j - 1) for j in range(n)])
    return LPProblem(c, A, b, ["<="] * n, objective="max", name=f"KM{n}")
