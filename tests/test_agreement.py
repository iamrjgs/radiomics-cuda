"""radiomics-cuda vs PyRadiomics and vs IBSI.

    pytest tests/test_agreement.py --tier standard
    RADIOMICS_CUDA_DEVICE=cuda pytest tests/test_agreement.py      # or emulated, cpu
"""
import pytest

from validation import cases, run


def pytest_generate_tests(metafunc):
    tier = metafunc.config.getoption("--tier")
    p = [pytest.param(s, sub, c, id=f"{s}-{sub.id}-{c.id}") for s in cases.SUITES
         for sub in cases.subjects(tier, s) for c in cases.SUITES[s](sub)]
    metafunc.parametrize("suite,subject,config", p)


def test_agreement(suite, subject, config, tier):
    r = run.run_case(suite, subject, config, tier)
    bad = [(x["feature"], x["error"]) for x in r["agreement"] if not x["ok"]]
    bad += [("IBSI", x["feature"], x["value"], x["reference"]) for x in r.get("ibsi_cuda") or []
            if not x["ok"] and not x["known"]]
    assert not bad
