"""Run all methods x workloads x seeds. Resumable: one CSV per (method, workload, seed)."""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dse.model import WORKLOADS  # noqa: E402
from dse.search import METHODS, run  # noqa: E402

RAW = Path(__file__).resolve().parents[1] / "results" / "raw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs=2, default=[0, 20], metavar=("START", "STOP"))
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--workloads", nargs="+", default=list(WORKLOADS))
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    for seed in range(*a.seeds):
        for wl in a.workloads:
            for m in a.methods:
                out = RAW / f"{m}__{wl}__{seed}.csv"
                if out.exists():
                    continue
                t0 = time.time()
                pd.DataFrame(run(m, wl, seed)).to_csv(out, index=False)
                print(f"{m:10s} {wl:14s} seed={seed:2d}  {time.time()-t0:5.1f}s", flush=True)


if __name__ == "__main__":
    main()
