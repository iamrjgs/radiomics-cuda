"""radiomics-cuda vs PyRadiomics and vs IBSI. xfails while the placeholder is in place.

    pytest tests/test_agreement.py --tier standard
"""
import pytest

import radiomics_cuda
from validation import cases, run


def pytest_generate_tests(metafunc):
    tier = metafunc.config.getoption("--tier")
    p = [pytest.param(s, sub, c, id=f"{s}-{sub.id}-{c.id}") for s in cases.SUITES
         for sub in cases.subjects(tier, s) for c in cases.SUITES[s](sub)]
    metafunc.parametrize("suite,subject,config", p)


@pytest.mark.xfail(radiomics_cuda.IS_PLACEHOLDER, reason="radiomics-cuda is a placeholder",
                   strict=False)
def test_agreement(suite, subject, config, tier):
    r = run.run_case(suite, subject, config, tier)
    bad = [(x["feature"], x["error"]) for x in r["agreement"] if not x["ok"]]
    bad += [("IBSI", x["feature"], x["value"], x["reference"]) for x in r.get("ibsi_cuda") or []
            if not x["ok"] and not x["known"]]
    assert not bad
