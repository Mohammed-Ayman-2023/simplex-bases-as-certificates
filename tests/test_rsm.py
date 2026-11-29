"""
test_rsm.py -- Unit and property tests (run:  python -m pytest -q tests).

  * every catalogue example reproduces its known (hand / textbook) answer;
  * all three basis representations and all pricing rules agree;
  * random LPs: objective, primal feasibility and strong duality vs. HiGHS;
  * Beale's example cycles without anti-cycling and terminates with it;
  * Klee-Minty: Dantzig's rule needs exactly 2^n - 1 pivots.
"""
import os
import sys

import numpy as np
import pytest
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))

from compare_scipy import to_scipy                                    # noqa: E402
from generators import klee_minty, random_general_lp, random_packing_lp  # noqa: E402
from problems import CATALOGUE, get                                   # noqa: E402
from rsm import BasisFactorization, solve                             # noqa: E402

METHODS = ["explicit", "pfi", "lu"]
RULES = ["dantzig", "bland", "steepest_edge"]


@pytest.mark.parametrize("entry", CATALOGUE, ids=[e["id"] for e in CATALOGUE])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("rule", RULES)
def test_catalogue(entry, method, rule):
    res = solve(entry["problem"], rule=rule, basis_method=method)
    k = entry["known"]
    assert res.status == k["status"]
    if "objective" in k:
        assert res.objective == pytest.approx(k["objective"], abs=1e-9)
    if "x" in k:
        np.testing.assert_allclose(res.x, k["x"], atol=1e-9)


def test_special_case_diagnostics():
    assert solve(get("S3")["problem"]).alternative_optima
    np.testing.assert_allclose(solve(get("S3")["problem"]).alt_x, [3, 1], atol=1e-9)
    assert solve(get("S8")["problem"]).optimal_ray is not None
    assert solve(get("S6")["problem"]).redundant_rows == [2]
    assert solve(get("S5")["problem"]).phase1.w_star == pytest.approx(4.0)
    np.testing.assert_allclose(solve(get("S4")["problem"]).unbounded_ray, [0, 1], atol=1e-12)


def test_beale_cycles_without_anticycling():
    p = get("S2")["problem"]
    assert solve(p, anticycling="none").status == "cycling"
    assert len(solve(p, anticycling="none").phase2.cycle) == 6
    assert solve(p, rule="bland").status == "optimal"


@pytest.mark.parametrize("n", range(2, 9))
def test_klee_minty_exponential(n):
    assert solve(klee_minty(n), rule="dantzig").iterations == 2 ** n - 1


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("gen", [random_packing_lp, random_general_lp])
def test_random_vs_highs(seed, gen):
    p = gen(15, 30, seed=seed)
    kw, s, _ = to_scipy(p)
    ref = linprog(method="highs", **kw)
    for method in METHODS:
        res = solve(p, basis_method=method, refactor_every=7)
        assert res.status == "optimal"
        assert res.objective == pytest.approx(s * ref.fun, rel=1e-9, abs=1e-9)
        # primal feasibility of the ORIGINAL constraints
        ax = p.A @ res.x
        for a, b, sense in zip(ax, p.b, p.senses):
            if sense == "<=": assert a <= b + 1e-8
            elif sense == ">=": assert a >= b - 1e-8
            else: assert a == pytest.approx(b, abs=1e-8)
        assert np.all(res.x >= -1e-10)
        # strong duality:  objective = b^T y  (y = shadow prices)
        assert res.objective == pytest.approx(p.b @ res.shadow_prices, rel=1e-8, abs=1e-8)


def test_ftran_btran_consistency():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 12))
    basis = [0, 2, 4, 6, 8, 10]
    for method in METHODS:
        fac = BasisFactorization(A, basis, method, refactor_every=100)
        for q, r in [(1, 0), (3, 2), (5, 4)]:
            fac.update(r, fac.ftran(A[:, q]), q)
        B = A[:, fac.basis]
        a, c = rng.normal(size=6), rng.normal(size=6)
        np.testing.assert_allclose(B @ fac.ftran(a), a, atol=1e-10)
        np.testing.assert_allclose(fac.btran(c) @ B, c, atol=1e-10)


@pytest.mark.parametrize("entry", CATALOGUE, ids=[e["id"] for e in CATALOGUE])
def test_certificates_verify(entry):
    from rsm.certificates import verify
    res = solve(entry["problem"])
    cert = verify(res)
    for key in ("primal", "dual", "gap", "alt", "ray", "farkas_dual"):
        if key in cert:
            assert cert[key] <= 1e-9, (key, cert)
    if res.status == "infeasible":
        assert cert["farkas_value"] > 0
    if res.status == "unbounded":
        assert cert["ray_cost"] < 0
