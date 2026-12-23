import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(p))


def pytest_addoption(parser):
    parser.addoption("--tier", default="smoke", choices=("smoke", "standard", "full"))


@pytest.fixture(scope="session")
def tier(request):
    return request.config.getoption("--tier")
