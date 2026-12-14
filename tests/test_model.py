import numpy as np
import pytest

from dse.model import (BL1_OPTIONS, PERMS, WORKLOADS, Config, DesignSpace, diagnose, evaluate)
from dse.repair import blind_repair, diagnosis_repair
from dse.search import N_SIM, run

CONV = WORKLOADS["resnet50_conv"]
BERT = WORKLOADS["bert_ffn"]
OPT_CONV = Config((2, 4, 1), (28, 32, 1152), PERMS.index(("M", "N", "K")), 4, 0, 3)
OPT_BERT = Config((4, 3, 1), (128, 32, 768), PERMS.index(("M", "N", "K")), 4, 0, 5)


def test_exact_optimum_conv_matches_hand_calculation():
    r = evaluate(OPT_CONV, CONV)
    assert r.valid
    assert r.latency == 129024                      # 14 tiles x 1152 steps x 8 MACs
    assert r.energy == pytest.approx(296.9, abs=0.05)
    assert r.edp == pytest.approx(3.83e7, rel=1e-3)


def test_exact_optimum_bert():
    r = evaluate(OPT_BERT, BERT)
    assert r.valid and r.latency == 1179648
    assert r.energy == pytest.approx(2783.5, abs=0.05)


def test_design_space_size():
    assert DesignSpace(CONV).size == pytest.approx(9.07e8, rel=1e-2)
    assert DesignSpace(BERT).size == pytest.approx(1.905e9, rel=1e-2)


def test_checker_reports_each_limit():
    c = Config((16, 16, 16), (1, 1, 1), 0, 5, 0, 0)   # tile too big, 64x32 PEs
    kinds = {v.kind for v in diagnose(c, CONV)}
    assert {"RF_OVERFLOW", "PE_EXCEEDED"} <= kinds


def test_sampled_configs_are_factor_consistent():
    ds = DesignSpace(CONV)
    for c in ds.sample_many(np.random.default_rng(0), 500):
        for d, a, b in zip(CONV, c.t1, c.t2):
            assert d % (a * b) == 0


def test_repairs_keep_divisibility_and_change_config():
    ds = DesignSpace(BERT)
    rng = np.random.default_rng(1)
    changed = 0
    for c in ds.sample_many(rng, 300):
        v = diagnose(c, BERT)
        if not v:
            continue
        for new in (diagnosis_repair(c, v), blind_repair(c, rng)):
            for d, a, b in zip(BERT, new.t1, new.t2):
                assert d % (a * b) == 0
        changed += diagnosis_repair(c, v) != c
    assert changed > 0


def test_pe_violation_repaired_in_one_step():
    c = Config((1, 1, 1), (1, 1, 1), 0, 5, 0, 0)
    new = diagnosis_repair(c, diagnose(c, CONV))
    assert not any(v.kind == "PE_EXCEEDED" for v in diagnose(new, CONV))


@pytest.mark.parametrize("m", ["random", "std_bo", "diag_only"])
def test_budget_is_exactly_60(m):
    rows = run(m, "bert_ffn", 3)
    assert len(rows) == N_SIM


def test_runs_are_reproducible():
    a = run("diag_cbo", "resnet50_conv", 5)
    b = run("diag_cbo", "resnet50_conv", 5)
    assert [r["config"] for r in a] == [r["config"] for r in b]
