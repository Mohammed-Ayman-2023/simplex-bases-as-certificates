"""
latex.py -- Export iteration histories and results as LaTeX tables.
Numbers that are (numerically) small rationals are printed as fractions,
which makes the tables easy to check by hand.
"""
from __future__ import annotations

from fractions import Fraction
from typing import List, Sequence

import numpy as np


def fmt(v, max_den=1000) -> str:
    if v is None:
        return "--"
    v = float(v)
    if np.isinf(v):
        return r"\infty" if v > 0 else r"-\infty"
    if abs(v) < 1e-10:
        return "0"
    fr = Fraction(v).limit_denominator(max_den)
    if abs(float(fr) - v) < 1e-9 * max(1.0, abs(v)):
        if fr.denominator == 1:
            return str(fr.numerator)
        sign = "-" if fr < 0 else ""
        return rf"{sign}\tfrac{{{abs(fr.numerator)}}}{{{fr.denominator}}}"
    return f"{v:.4g}"


def vec(v: Sequence[float]) -> str:
    return "(" + ",\\, ".join(fmt(x) for x in v) + ")"


def label(labels, j, artificial=()):
    s = labels[j]
    name = s[0] + "_{" + s[1:] + "}"
    return name + ("^{a}" if j in artificial else "")


def history_table(history, labels, artificial=(), caption="", lab="",
                  show_r=True, obj="f") -> str:
    """One row per iteration:  k | B | x_B | lambda | r_N | in | out | theta | f"""
    rows: List[str] = []
    for rec in history:
        B = "\\{" + ",".join(label(labels, j, artificial) for j in rec.basis) + "\\}"
        r_part = ""
        if show_r:
            r_part = "$" + ",\\ ".join(
                f"r_{{{j + 1}}}{{=}}{fmt(v)}" for j, v in sorted(rec.r.items())) + "$"
        ent = ("$" + label(labels, rec.entering, artificial) + "$"
               if rec.entering is not None else r"\textsc{opt}")
        lev = ("$" + label(labels, rec.leaving, artificial) + "$"
               if rec.leaving is not None else
               (r"\textsc{unb}" if rec.note == "unbounded" else "--"))
        th = "$" + fmt(rec.theta) + "$" if rec.theta is not None else "--"
        flag = r"$^{\dagger}$" if rec.degenerate else ""
        rows.append(f"{rec.k} & ${B}$ & ${vec(rec.x_B)}$ & ${vec(rec.lam)}$ & "
                    + (f"{r_part} & " if show_r else "")
                    + f"{ent} & {lev} & {th}{flag} & ${fmt(rec.f)}$ \\\\")
    nonbasic_hdr = r"$r_j$ ($j$ non-basic)"
    cols = "r l l l " + ("l " if show_r else "") + "c c c r"
    head = (r"$k$ & $\mathcal{B}$ & $\mathbf{x}_B$ & $\boldsymbol{\lambda}^{T}$ & "
            + (nonbasic_hdr + " & " if show_r else "")
            + r"in & out & $\theta$ & $" + obj + r"$ \\")
    body = "\n".join(rows)
    return (
        "\\begin{table}[H]\n\\centering\\scriptsize\n"
        f"\\caption{{{caption}}}\\label{{{lab}}}\n"
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
        f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head}\n\\midrule\n{body}\n"
        "\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def _lin(coefs, labels, artificial=()):
    terms = []
    for j, a in enumerate(coefs):
        if abs(a) < 1e-12:
            continue
        s = fmt(abs(a))
        s = "" if s == "1" else s
        name = labels[j][0] + "_{" + labels[j][1:] + "}"
        if j in artificial:
            name += "^{a}"
        sign = "-" if a < 0 else "+"
        terms.append((sign, f"{s}{name}"))
    if not terms:
        return "0"
    out = ("-" if terms[0][0] == "-" else "") + terms[0][1]
    for sign, t in terms[1:]:
        out += f" {sign} {t}"
    return out


def standard_form_latex(sf, phase1=False) -> str:
    """Display the standard form  Min f = c^T x, Ax = b, x >= 0 (lecture style)."""
    art = set(sf.artificial)
    if phase1 and art:
        obj = r"\text{Min } w = {}& " + " + ".join(
            sf.labels[j][0] + "_{" + sf.labels[j][1:] + "}^{a}" for j in sorted(art))
    else:
        cc = sf.c.copy()
        obj = r"\text{Min } f = {}& " + _lin(cc, sf.labels, art)
    lines = [obj + r" \\"]
    for i in range(sf.m):
        pre = r"\text{s.t.}\quad " if i == 0 else r"\quad "
        lines.append(pre + "& " + _lin(sf.A[i], sf.labels, art)
                     + f" = {fmt(sf.b[i])}" + r" \\")
    lines.append(r"& x_j \ge 0,\quad j = 1,\dots," + str(sf.N))
    return "\\begin{align*}\n" + "\n".join(lines) + "\n\\end{align*}\n"
