"""The six search methods of Section 2.4. Every evaluation counts toward the budget."""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .model import WORKLOADS, Config, DesignSpace, evaluate
from .repair import blind_repair, diagnosis_repair

METHODS = ["random", "std_bo", "cbo", "blind_cbo", "diag_cbo", "diag_only"]
LABELS = {
    "random": "Random search", "std_bo": "Standard BO", "cbo": "Constrained BO",
    "blind_cbo": "Blind repair + constrained BO",
    "diag_cbo": "Diagnosis repair + constrained BO", "diag_only": "Diagnosis repair only",
}
N_SIM = 60
N_REPAIR_STAGE = 20     # repair is active during the first 20 evaluations (method v)
N_INIT = {"std_bo": 10, "cbo": 20, "blind_cbo": 20, "diag_cbo": 20}
POOL = 2000
EI_XI = 0.01
PENALTY_W = 1.5


def _targets(hist):
    """Eq. (7): surrogate target; returns (y, valid_mask)."""
    valid = np.array([h["res"].valid for h in hist])
    logs = np.array([math.log10(h["res"].edp) if h["res"].valid else np.nan for h in hist])
    yw = np.nanmax(logs)
    y = np.where(valid, logs,
                 yw + PENALTY_W * (0.1 + np.log10(1 + np.array([h["res"].severity for h in hist]))))
    return y, valid


def _bo_step(hist, ds, rng, seen, use_pv, seed):
    """Pick the next candidate by EI (x p_valid if use_pv) over a pool of 2000 unseen configs."""
    if not any(h["res"].valid for h in hist):
        return ds.sample(rng)
    y, valid = _targets(hist)
    X = np.array([DesignSpace.encode(h["cfg"]) for h in hist])
    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=3.0, nu=2.5,
                                                       length_scale_bounds=(0.1, 50.0)) \
        + WhiteKernel(1e-2, (1e-6, 1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp = GaussianProcessRegressor(kernel, normalize_y=True, random_state=seed).fit(X, y)
    Xp, arrs = ds.sample_pool(rng, POOL)
    mu, sd = gp.predict(Xp, return_std=True)
    sd = np.maximum(sd, 1e-9)
    best = y[valid].min()
    z = (best - mu - EI_XI) / sd
    ei = (best - mu - EI_XI) * norm.cdf(z) + sd * norm.pdf(z)
    score = ei
    if use_pv:
        if valid.all():
            pv = np.ones(POOL)
        else:
            rf = RandomForestClassifier(50, random_state=seed, n_jobs=1).fit(X, valid.astype(int))
            pv = rf.predict_proba(Xp)[:, list(rf.classes_).index(1)] if 1 in rf.classes_ \
                else np.zeros(POOL)
        score = ei * pv + 1e-12 * pv
    for j in np.argsort(-score):
        c = ds.config_at(arrs, int(j))
        if c.key() not in seen:
            return c
    return ds.sample(rng)


def run(method: str, wl_name: str, seed: int, n_sim: int = N_SIM) -> list[dict]:
    wl = WORKLOADS[wl_name]
    ds = DesignSpace(wl)
    rng = np.random.default_rng(seed)
    hist: list[dict] = []
    seen: set = set()
    for t in range(n_sim):
        is_repair = False
        cfg = None
        last = hist[-1] if hist else None
        pending = last is not None and not last["res"].valid
        if method == "random":
            cfg = ds.sample(rng)
        elif method == "diag_only" or (method in ("diag_cbo", "blind_cbo") and t < N_REPAIR_STAGE):
            if pending:
                if method == "blind_cbo":
                    cand = blind_repair(last["cfg"], rng)
                else:
                    cand = diagnosis_repair(last["cfg"], last["res"].violations)
                if cand.key() not in seen:
                    cfg, is_repair = cand, True
            if cfg is None:
                cfg = ds.sample(rng)
        else:                                   # BO phase
            if t < N_INIT.get(method, 0):
                cfg = ds.sample(rng)
            else:
                cfg = _bo_step(hist, ds, rng, seen, method != "std_bo", seed * 1000 + t)
        res = evaluate(cfg, wl)
        seen.add(cfg.key())
        hist.append(dict(cfg=cfg, res=res, is_repair=is_repair))
    rows = []
    for i, h in enumerate(hist, 1):
        r = h["res"]
        rows.append(dict(method=method, workload=wl_name, seed=seed, iter=i,
                         is_repair=int(h["is_repair"]), valid=int(r.valid),
                         violations="|".join(v.kind for v in r.violations),
                         n_violations=len(r.violations),
                         energy_uJ=r.energy, latency_cycles=r.latency, area_mm2=r.area,
                         edp=r.edp, config=str(h["cfg"].key())))
    return rows
