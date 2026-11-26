import multiprocessing

import pytest

from data.gen import Generator
from environment.env import SCHEDULERS, make_scheduler
from environment.state import State
from environment.util import Utility


@pytest.fixture
def state(tmp_resources):
    manager = multiprocessing.Manager()
    devices = Generator.get_devices()
    st = State(devices=devices, jobs=Generator.get_jobs(),
               tasks=Generator.get_tasks(), manager=manager)
    yield st
    manager.shutdown()


def test_unknown_scheduler_is_rejected(state):
    with pytest.raises(ValueError, match="Unknown scheduler_type"):
        make_scheduler("does-not-exist", state, state.db_devices)


def test_drl_without_model_is_rejected(state):
    with pytest.raises(ValueError, match="drl"):
        make_scheduler("drl", state, state.db_devices)


@pytest.mark.parametrize("name", ["offline", "heuristic", "evolutionary", "online"])
def test_wired_schedulers_return_valid_actions(state, name):
    scheduler = make_scheduler(name, state, state.db_devices)
    util = Utility(devices=state.db_devices)
    for task in list(state.db_tasks.values())[:10]:
        d, c, freq, volt = scheduler.schedule(task_features=util.get_input(task), task=task)
        assert 0 <= d < len(state.db_devices)
        cores = state.db_devices[d]["voltages_frequencies"]
        assert 0 <= c < len(cores)
        if name != "online":  # online returns placeholder (0, 0) frequency/voltage
            assert (freq, volt) in [tuple(x) for x in cores[c]]


def test_scheduler_registry_covers_documented_modes():
    assert set(SCHEDULERS) == {"offline", "heuristic", "evolutionary", "online", "drl"}
