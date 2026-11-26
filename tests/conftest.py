import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from configs import jobs_config  # noqa: E402
from data.gen import Generator  # noqa: E402


@pytest.fixture
def tmp_resources(tmp_path, monkeypatch):
    """Redirect generated CSVs to a temporary directory with a small workload."""
    res = tmp_path / "resources"
    monkeypatch.setattr(Generator, "devices_path", str(res / "scattered_devices.csv"))
    monkeypatch.setattr(Generator, "job_path", str(res / "jobs.csv"))
    monkeypatch.setattr(Generator, "tasks_path", str(res / "tasks.csv"))
    monkeypatch.setitem(jobs_config, "num_jobs", 4)
    return res
