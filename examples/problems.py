"""
problems.py -- Catalogue of the test problems used in the report.

Every entry: (id, category, description, LPProblem, known answer or None).
Known answers were derived by hand / from the cited textbooks and are used
by the unit tests.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsm import LPProblem  # noqa: E402

LE, GE, EQ = "<=", ">=", "="

CATALOGUE = [
    # ------------------------------------------------------------ regular
    dict(id="R1", category="Regular",
         desc="Two-variable product mix (Hillier--Lieberman `Wyndor')",
         problem=LPProblem(c=[3, 5], A=[[1, 0], [0, 2], [3, 2]], b=[4, 12, 18],
                           senses=[LE, LE, LE], objective="max", name="R1"),
         known=dict(status="optimal", objective=36, x=[2, 6])),
    dict(id="R2", category="Regular",
         desc="Three-variable resource allocation (Chv\\'atal, Ch.~2)",
         problem=LPProblem(c=[5, 4, 3], A=[[2, 3, 1], [4, 1, 2], [3, 4, 2]],
                           b=[5, 11, 8], senses=[LE, LE, LE], objective="max",
                           name="R2"),
         known=dict(status="optimal", objective=13, x=[2, 0, 1])),
    # ------------------------------------------------------------ two-phase
    dict(id="T1", category="Two-phase",
         desc="Mixed $=,\\ge,\\le$ constraints (Taha, \\S3.4)",
         problem=LPProblem(c=[4, 1], A=[[3, 1], [4, 3], [1, 2]], b=[3, 6, 4],
                           senses=[EQ, GE, LE], objective="min", name="T1"),
         known=dict(status="optimal", objective=17 / 5, x=[2 / 5, 9 / 5])),
    dict(id="T2", category="Two-phase",
         desc="Blending problem with an equality (Winston's Bevco problem)",
         problem=LPProblem(c=[2, 3], A=[[0.5, 0.25], [1, 3], [1, 1]],
                           b=[4, 20, 10], senses=[LE, GE, EQ], objective="min",
                           name="T2"),
         known=dict(status="optimal", objective=25, x=[5, 5])),
    dict(id="T3", category="Two-phase",
         desc="Negative right-hand side and a free variable",
         problem=LPProblem(c=[1, 2], A=[[1, -1], [1, 1]], b=[-2, 1],
                           senses=[LE, GE], objective="min", free=[True, False],
                           name="T3"),
         known=dict(status="optimal", objective=2.5, x=[-0.5, 1.5])),
    # ------------------------------------------------------------ special
    dict(id="S1", category="Degenerate",
         desc="Degenerate vertex, no cycling (Taha, \\S3.5)",
         problem=LPProblem(c=[3, 9], A=[[1, 4], [1, 2]], b=[8, 4],
                           senses=[LE, LE], objective="max", name="S1"),
         known=dict(status="optimal", objective=18, x=[0, 2])),
    dict(id="S2", category="Cycling",
         desc="Beale's (1955) cycling example",
         problem=LPProblem(c=[-0.75, 150, -0.02, 6],
                           A=[[0.25, -60, -0.04, 9], [0.5, -90, -0.02, 3],
                              [0, 0, 1, 0]],
                           b=[0, 0, 1], senses=[LE, LE, LE], objective="min",
                           name="S2"),
         known=dict(status="optimal", objective=-0.05, x=[0.04, 0, 1, 0])),
    dict(id="S3", category="Alternative optima",
         desc="Objective parallel to a binding constraint (Taha, \\S3.5)",
         problem=LPProblem(c=[2, 4], A=[[1, 2], [1, 1]], b=[5, 4],
                           senses=[LE, LE], objective="max", name="S3"),
         known=dict(status="optimal", objective=10)),
    dict(id="S4", category="Unbounded",
         desc="Unbounded objective (Taha, \\S3.5)",
         problem=LPProblem(c=[2, 1], A=[[1, -1], [2, 0]], b=[10, 40],
                           senses=[LE, LE], objective="max", name="S4"),
         known=dict(status="unbounded")),
    dict(id="S5", category="Infeasible",
         desc="Empty feasible region (Taha, \\S3.5)",
         problem=LPProblem(c=[3, 2], A=[[2, 1], [3, 4]], b=[2, 12],
                           senses=[LE, GE], objective="max", name="S5"),
         known=dict(status="infeasible")),
    dict(id="S6", category="Redundant",
         desc="Linearly dependent equality constraints (row 3 = row 1 + row 2)",
         problem=LPProblem(c=[1, 2, 3], A=[[1, 1, 1], [1, -1, 2], [2, 0, 3]],
                           b=[4, 2, 6], senses=[EQ, EQ, EQ], objective="min",
                           name="S6"),
         known=dict(status="optimal", objective=5, x=[3, 1, 0])),
    dict(id="S7", category="Unbounded region",
         desc="Unbounded feasible region, finite optimum",
         problem=LPProblem(c=[2, 3], A=[[1, 1], [1, 3]], b=[4, 6],
                           senses=[GE, GE], objective="min", name="S7"),
         known=dict(status="optimal", objective=9, x=[3, 1])),
    dict(id="S8", category="Alternative optima",
         desc="Unbounded set of optimal solutions (optimal ray)",
         problem=LPProblem(c=[-1, 1], A=[[1, -1]], b=[2], senses=[LE],
                           objective="min", name="S8"),
         known=dict(status="optimal", objective=-2)),
]


def get(pid):
    for e in CATALOGUE:
        if e["id"] == pid:
            return e
    raise KeyError(pid)
