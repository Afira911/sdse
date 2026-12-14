"""Exact optimum of the analytical model by exhaustive enumeration (Table 4).

Energy never decreases when a buffer grows, latency does not depend on buffer
capacity, and area grows with buffers, so for each tiling / loop order / PE
array only the smallest fitting buffers need to be enumerated.
Also reports design-space size and validity statistics of uniform samples
(Section 3.1).
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dse.model import (A_MAX, BL1_OPTIONS, BL2_OPTIONS, P_MAX, PE_OPTIONS, PERMS,  # noqa: E402
                       WORKLOADS, DesignSpace, area_mm2, cost, diagnose, footprint)


def smallest_fit(need, options):
    opts = np.array(options)
    idx = np.searchsorted(opts, need, side="left")
    ok = idx < len(opts)
    return np.where(ok, idx, 0), ok


def exact(wl):
    ds = DesignSpace(wl)
    grids = np.meshgrid(*[np.arange(len(p)) for p in ds.pairs], indexing="ij")
    pr = [np.array(p) for p in ds.pairs]
    t1 = [pr[i][grids[i].ravel(), 0].astype(np.int64) for i in range(3)]
    t2 = [pr[i][grids[i].ravel(), 1].astype(np.int64) for i in range(3)]
    f1 = footprint(*t1)
    tile2 = [a * b for a, b in zip(t1, t2)]
    f2 = footprint(*tile2) / 1024.0
    i1, ok1 = smallest_fit(f1, BL1_OPTIONS)
    i2, ok2 = smallest_fit(f2, BL2_OPTIONS)
    ok = ok1 & ok2
    bl1 = np.array(BL1_OPTIONS)[i1]
    bl2 = np.array(BL2_OPTIONS)[i2]
    best = (np.inf, None)
    for o, perm in enumerate(PERMS):
        for p, (px, py) in enumerate(PE_OPTIONS):
            if px * py > P_MAX:
                continue
            good = ok & (area_mm2(px * py, bl1, bl2) <= A_MAX)
            if not good.any():
                continue
            e, l, edp = cost(wl, tuple(t[good] for t in t1), tuple(t[good] for t in t2),
                             perm, px, py, bl1[good], bl2[good])
            j = int(np.argmin(edp))
            if edp[j] < best[0]:
                best = (float(edp[j]), dict(
                    edp=float(edp[j]), energy=float(e[j]), latency=float(l[j]),
                    area=float(area_mm2(px * py, bl1[good][j], bl2[good][j])),
                    t1=[int(t[good][j]) for t in t1], t2=[int(t[good][j]) for t in t2],
                    order="".join(perm), pe=f"{px}x{py}",
                    bl1=int(bl1[good][j]), bl2=int(bl2[good][j])))
    return best[1]


def sample_stats(wl, n=50000, seed=0):
    ds = DesignSpace(wl)
    rng = np.random.default_rng(seed)
    cnt = {"valid": 0, "RF_OVERFLOW": 0, "SRAM_OVERFLOW": 0, "PE_EXCEEDED": 0, "AREA_EXCEEDED": 0}
    for c in ds.sample_many(rng, n):
        v = diagnose(c, wl)
        cnt["valid"] += not v
        for x in v:
            cnt[x.kind] += 1
    return {k: 100.0 * x / n for k, x in cnt.items()}


if __name__ == "__main__":
    out = {}
    for name, wl in WORKLOADS.items():
        out[name] = dict(space_size=DesignSpace(wl).size, optimum=exact(wl),
                         sample_stats_pct=sample_stats(wl))
        print(name, json.dumps(out[name], indent=1))
    res = Path(__file__).resolve().parents[1] / "results"
    res.mkdir(exist_ok=True)
    (res / "exact_optimum.json").write_text(json.dumps(out, indent=1))
