"""Design space, constraint checker with diagnosis, and analytical cost model.

Implements Section 2.1-2.3 of the manuscript (Eqs. 1-6). The cost model is
vectorised with NumPy so the same code serves single evaluations and the
exhaustive search for the exact optimum.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

DIMS = ("M", "N", "K")
PERMS = list(itertools.permutations(DIMS))            # outermost -> innermost
PE_OPTIONS = [(8, 8), (16, 8), (16, 16), (32, 16), (32, 32), (64, 32)]
BL1_OPTIONS = [64, 128, 256, 512, 1024, 2048]          # bytes per PE
BL2_OPTIONS = [32, 64, 128, 256, 512, 1024]            # KB
P_MAX = 1024
A_MAX = 5.0
WORKLOADS = {                                          # (M, N, K)
    "resnet50_conv": (784, 128, 1152),
    "bert_ffn": (512, 3072, 768),
}
# tensor -> (dimensions that index it, dimension that does not)
TENSORS = {"A": ("M", "K", "N"), "B": ("K", "N", "M"), "C": ("M", "N", "K")}


def divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def tile_pairs(dim: int) -> list[tuple[int, int]]:
    """All (T1, T2) with T1*T2 dividing dim (factor-consistent tiling)."""
    return [(t1, t2) for t1 in divisors(dim) for t2 in divisors(dim // t1)]


@dataclass(frozen=True)
class Config:
    t1: tuple[int, int, int]   # first-level tile sizes (M, N, K)
    t2: tuple[int, int, int]   # first-level tiles per second-level tile
    order: int                 # index into PERMS
    pe: int                    # index into PE_OPTIONS
    b1: int                    # index into BL1_OPTIONS
    b2: int                    # index into BL2_OPTIONS

    def key(self):
        return (self.t1, self.t2, self.order, self.pe, self.b1, self.b2)


def footprint(tm, tn, tk):
    """Eq. (2): bytes of one tile (1-byte inputs/weights, 4-byte partial sums)."""
    return tm * tk + tk * tn + 4 * tm * tn


def area_mm2(p, bl1, bl2):
    """Eq. (3) left-hand side."""
    return 1.15 * (0.0008 * p + 0.004 * p * bl1 / 1024 + 0.002 * bl2)


def _reload(order, n):
    """Reload factor of every tensor for a loop order (outermost first)."""
    pos = {d: i for i, d in enumerate(order)}
    out = {}
    for t, (_, _, r) in TENSORS.items():
        inner_busy = np.zeros(np.shape(n[r]), dtype=bool)
        for d in order:
            if pos[d] > pos[r]:
                inner_busy = inner_busy | (n[d] > 1)
        out[t] = np.where(inner_busy, n[r], 1)
    return out


def _traffic(m, n, k, f):
    """Eq. (4): bytes moved for a (sub)problem of size m x n x k."""
    return m * k * f["A"] + k * n * f["B"] + 4 * m * n * (2 * f["C"] - 1)


def cost(wl, t1, t2, order, px, py, bl1, bl2):
    """Eqs. (5)-(6). Arrays broadcast; returns energy_uJ, latency, edp, area, valid parts.

    t1, t2: tuples of three arrays (M, N, K). order: tuple of dim names.
    """
    M, N, K = (np.int64(v) for v in wl)
    tile2 = tuple(a * b for a, b in zip(t1, t2))
    n_dram = {d: np.asarray(v) for d, v in zip(DIMS, (M // tile2[0], N // tile2[1], K // tile2[2]))}
    vd = _traffic(M, N, K, _reload(order, n_dram))
    n_in = {"M": -(-t2[0] // px), "N": -(-t2[1] // py), "K": np.asarray(t2[2])}
    vs_tile = _traffic(tile2[0], tile2[1], tile2[2], _reload(order, n_in))
    n_tiles2 = n_dram["M"] * n_dram["N"] * n_dram["K"]
    vs = vs_tile * n_tiles2
    steps = n_in["M"] * n_in["N"] * n_in["K"]
    cyc = n_tiles2 * steps * t1[0] * t1[1] * t1[2]
    w = float(M) * float(N) * float(K)
    e_pj = (80.0 * vd + 8.0 * np.sqrt(bl2 / 256.0) * vs
            + 1.5 * np.sqrt(bl1 / 512.0) * w + 0.8 * w)
    lat = np.maximum(np.maximum(cyc, vs / 128.0), vd / 16.0)
    e_uj = e_pj / 1e6
    return e_uj, lat, e_uj * lat


@dataclass
class Violation:
    kind: str          # RF_OVERFLOW | SRAM_OVERFLOW | PE_EXCEEDED | AREA_EXCEEDED
    level: str         # L1_RF | L2_SRAM | PE_ARRAY | CHIP
    tensor: str | None  # tensor with the largest share of the tile
    required: float
    available: float

    @property
    def excess(self) -> float:
        return max(0.0, (self.required - self.available) / self.available)


def dominant_tensor(tm, tn, tk) -> str:
    share = {"A": tm * tk, "B": tk * tn, "C": 4 * tm * tn}
    return max(share, key=share.get)


def diagnose(c: Config, wl) -> list[Violation]:
    """Constraint checker: one Violation per violated limit (Section 2.2)."""
    out: list[Violation] = []
    px, py = PE_OPTIONS[c.pe]
    p = px * py
    bl1, bl2 = BL1_OPTIONS[c.b1], BL2_OPTIONS[c.b2]
    f1 = footprint(*c.t1)
    if f1 > bl1:
        out.append(Violation("RF_OVERFLOW", "L1_RF", dominant_tensor(*c.t1), f1, bl1))
    tile2 = tuple(a * b for a, b in zip(c.t1, c.t2))
    f2 = footprint(*tile2) / 1024.0
    if f2 > bl2:
        out.append(Violation("SRAM_OVERFLOW", "L2_SRAM", dominant_tensor(*tile2), f2, bl2))
    if p > P_MAX:
        out.append(Violation("PE_EXCEEDED", "PE_ARRAY", None, p, P_MAX))
    a = float(area_mm2(p, bl1, bl2))
    if a > A_MAX:
        out.append(Violation("AREA_EXCEEDED", "CHIP", None, a, A_MAX))
    return out


@dataclass
class Result:
    valid: bool
    violations: list[Violation]
    energy: float | None
    latency: float | None
    edp: float | None
    area: float
    severity: float            # s(x): sum of relative excesses


def evaluate(c: Config, wl) -> Result:
    v = diagnose(c, wl)
    px, py = PE_OPTIONS[c.pe]
    area = float(area_mm2(px * py, BL1_OPTIONS[c.b1], BL2_OPTIONS[c.b2]))
    if v:
        return Result(False, v, None, None, None, area, sum(x.excess for x in v))
    e, l, edp = cost(wl, tuple(np.int64(t) for t in c.t1), tuple(np.int64(t) for t in c.t2),
                     PERMS[c.order], px, py, BL1_OPTIONS[c.b1], BL2_OPTIONS[c.b2])
    return Result(True, [], float(e), float(l), float(edp), area, 0.0)


class DesignSpace:
    def __init__(self, wl):
        self.wl = wl
        self.pairs = [tile_pairs(d) for d in wl]

    @property
    def size(self) -> int:
        n = 1
        for p in self.pairs:
            n *= len(p)
        return n * len(PERMS) * len(PE_OPTIONS) * len(BL1_OPTIONS) * len(BL2_OPTIONS)

    def sample(self, rng: np.random.Generator) -> Config:
        ch = [self.pairs[i][rng.integers(len(self.pairs[i]))] for i in range(3)]
        return Config(tuple(c[0] for c in ch), tuple(c[1] for c in ch),
                      int(rng.integers(len(PERMS))), int(rng.integers(len(PE_OPTIONS))),
                      int(rng.integers(len(BL1_OPTIONS))), int(rng.integers(len(BL2_OPTIONS))))

    def sample_many(self, rng, n):
        idx = [rng.integers(len(self.pairs[i]), size=n) for i in range(3)]
        order = rng.integers(len(PERMS), size=n)
        pe = rng.integers(len(PE_OPTIONS), size=n)
        b1 = rng.integers(len(BL1_OPTIONS), size=n)
        b2 = rng.integers(len(BL2_OPTIONS), size=n)
        out = []
        for j in range(n):
            ch = [self.pairs[i][idx[i][j]] for i in range(3)]
            out.append(Config(tuple(c[0] for c in ch), tuple(c[1] for c in ch),
                              int(order[j]), int(pe[j]), int(b1[j]), int(b2[j])))
        return out

    def sample_pool(self, rng, n):
        """Vectorised pool of n factor-consistent candidates: (features, index arrays)."""
        idx = [rng.integers(len(self.pairs[i]), size=n) for i in range(3)]
        arr = [np.array(p) for p in self.pairs]
        t1 = np.stack([arr[i][idx[i], 0] for i in range(3)], 1)
        t2 = np.stack([arr[i][idx[i], 1] for i in range(3)], 1)
        order = rng.integers(len(PERMS), size=n)
        pe = rng.integers(len(PE_OPTIONS), size=n)
        b1 = rng.integers(len(BL1_OPTIONS), size=n)
        b2 = rng.integers(len(BL2_OPTIONS), size=n)
        oh = np.zeros((n, len(PERMS)))
        oh[np.arange(n), order] = 1.0
        px = np.log2([p[0] for p in PE_OPTIONS])[pe]
        py = np.log2([p[1] for p in PE_OPTIONS])[pe]
        hw = np.stack([px, py, np.log2(BL1_OPTIONS)[b1], np.log2(BL2_OPTIONS)[b2]], 1)
        X = np.hstack([np.log2(t1), np.log2(t2), oh, hw])
        return X, (t1, t2, order, pe, b1, b2)

    @staticmethod
    def config_at(arrs, j) -> Config:
        t1, t2, order, pe, b1, b2 = arrs
        return Config(tuple(int(v) for v in t1[j]), tuple(int(v) for v in t2[j]),
                      int(order[j]), int(pe[j]), int(b1[j]), int(b2[j]))

    @staticmethod
    def encode(c: Config) -> np.ndarray:
        """Log-scale tiles and hardware, one-hot loop order (16 features)."""
        px, py = PE_OPTIONS[c.pe]
        oh = np.zeros(len(PERMS))
        oh[c.order] = 1.0
        return np.concatenate([np.log2(c.t1), np.log2(c.t2), oh,
                               [math.log2(px), math.log2(py),
                                math.log2(BL1_OPTIONS[c.b1]), math.log2(BL2_OPTIONS[c.b2])]])
