# Diagnosis-guided Bayesian optimization for systolic-array memory-hierarchy DSE

Code and data for the manuscript *Diagnosis-Guided Bayesian Optimization for Systolic Accelerator
Memory Hierarchy Design*. Everything here is an **analytical model** (Eqs. 1-8 of the manuscript);
it is not Timeloop/Accelergy, contains no LLM, and its coefficients are modelling assumptions.

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                                        # 11 tests, ~6 s
python scripts/exact_optimum.py                         # Table 4 + Section 3.1 (≈5 s)
python scripts/run_experiments.py --seeds 0 20          # 6 methods x 2 workloads x 20 seeds (≈5 min)
python scripts/analyze.py                               # tables, Wilcoxon+Holm, Figure 2
```
Outputs: `results/exact_optimum.json`, `results/master_log.csv` (14,400 evaluations),
`results/tables.md`, `results/stats_wilcoxon_holm.csv`, `results/fig_convergence.png`.
Runs are deterministic for a given seed (seeds 0-19); raw per-run logs are in `results/raw/`.

## Layout
- `dse/model.py`   design space, constraint checker with diagnosis, vectorised cost model
- `dse/repair.py`  diagnosis-driven repair (Table 3) and blind repair
- `dse/search.py`  the six search methods
- `scripts/`       exact optimum, experiment runner, analysis
- `tests/`         hand-checked optimum, divisibility, budget, reproducibility
