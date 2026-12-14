"""Repair rules: diagnosis-driven (Table 3) and blind (random neighbour)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .model import (BL1_OPTIONS, BL2_OPTIONS, PE_OPTIONS, Config, Violation, area_mm2,
                    dominant_tensor, footprint)

TENSOR_IDX = {"A": (0, 2), "B": (2, 1), "C": (0, 1)}   # indices into (M, N, K)


def smallest_prime_factor(n: int) -> int:
    p = 2
    while p * p <= n:
        if n % p == 0:
            return p
        p += 1
    return n


def shrink(v: int) -> int:
    """Remove the smallest prime factor; keeps divisibility of the dimension."""
    return v if v == 1 else v // smallest_prime_factor(v)


def _shrink_largest(t, idxs):
    """Shrink the largest entry (>1) among idxs; returns new tuple or None."""
    cand = [i for i in idxs if t[i] > 1]
    if not cand:
        return None
    i = max(cand, key=lambda k: t[k])
    out = list(t)
    out[i] = shrink(t[i])
    return tuple(out)


def _fit_index(need, options):
    for j, o in enumerate(options):
        if o >= need:
            return j
    return None


def diagnosis_repair(c: Config, viol: list[Violation]) -> Config:
    """Apply Table 3 to every violated limit in one step."""
    kinds = {v.kind for v in viol}
    area_v = "AREA_EXCEEDED" in kinds
    cur = c
    if "PE_EXCEEDED" in kinds:
        cur = replace(cur, pe=max(cur.pe - 1, 0))
    if area_v:
        px, py = PE_OPTIONS[cur.pe]
        p = px * py
        comp = {"pe": 0.0008 * p, "b1": 0.004 * p * BL1_OPTIONS[cur.b1] / 1024,
                "b2": 0.002 * BL2_OPTIONS[cur.b2]}
        if area_mm2(p, BL1_OPTIONS[cur.b1], BL2_OPTIONS[cur.b2]) > 5.0:
            big = max(comp, key=comp.get)
            if big == "pe":
                cur = replace(cur, pe=max(cur.pe - 1, 0))
            elif big == "b1":
                cur = replace(cur, b1=max(cur.b1 - 1, 0))
            else:
                cur = replace(cur, b2=max(cur.b2 - 1, 0))
    if "RF_OVERFLOW" in kinds:
        f1 = footprint(*cur.t1)
        j = _fit_index(f1, BL1_OPTIONS)
        if j is not None and BL1_OPTIONS[j] <= 2 * BL1_OPTIONS[cur.b1] and not area_v:
            cur = replace(cur, b1=max(j, cur.b1))
        else:
            new = _shrink_largest(cur.t1, TENSOR_IDX[dominant_tensor(*cur.t1)])
            if new is not None:
                cur = replace(cur, t1=new)
            elif j is not None and not area_v:
                cur = replace(cur, b1=max(j, cur.b1))
    if "SRAM_OVERFLOW" in kinds:
        tile2 = tuple(a * b for a, b in zip(cur.t1, cur.t2))
        f2 = footprint(*tile2) / 1024.0
        if f2 > BL2_OPTIONS[cur.b2]:
            j = _fit_index(f2, BL2_OPTIONS)
            if j is not None and BL2_OPTIONS[j] <= 2 * BL2_OPTIONS[cur.b2] and not area_v:
                cur = replace(cur, b2=max(j, cur.b2))
            else:
                idxs = TENSOR_IDX[dominant_tensor(*tile2)]
                new2 = _shrink_largest(cur.t2, idxs)
                if new2 is not None:
                    cur = replace(cur, t2=new2)
                else:
                    new1 = _shrink_largest(cur.t1, idxs)
                    if new1 is not None:
                        cur = replace(cur, t1=new1)
    return cur


def blind_repair(c: Config, rng: np.random.Generator) -> Config:
    """Change one random parameter to a neighbouring value, without diagnosis."""
    options = []
    for lvl in ("t1", "t2"):
        for i in range(3):
            if getattr(c, lvl)[i] > 1:
                options.append((lvl, i))
    if c.pe > 0:
        options.append(("pe", 0))
    options += [("b1", 0), ("b2", 0)]
    kind, i = options[rng.integers(len(options))]
    if kind in ("t1", "t2"):
        t = list(getattr(c, kind))
        t[i] = shrink(t[i])
        return replace(c, **{kind: tuple(t)})
    if kind == "pe":
        return replace(c, pe=c.pe - 1)
    n = len(BL1_OPTIONS if kind == "b1" else BL2_OPTIONS)
    step = 1 if rng.random() < 0.5 else -1
    return replace(c, **{kind: int(np.clip(getattr(c, kind) + step, 0, n - 1))})
