from configs import devices_config, environment_config, jobs_config, learning_config
from environment.env import SCHEDULERS


def _is_range(r):
    return len(r) == 2 and r[0] <= r[1]


def test_job_config_ranges():
    assert jobs_config["num_jobs"] >= 1
    assert 1 <= jobs_config["min_num_nodes_dag"] <= jobs_config["max_num_nodes_dag"]
    task = jobs_config["task"]
    for key in ("input_size", "output_size", "computational_load"):
        assert _is_range(task[key]) and task[key][0] > 0
    assert abs(sum(task["safe_measurement"]) - 1.0) < 1e-9


def test_device_configs():
    kinds = jobs_config["task"]["task_kinds"]
    for name, cfg in devices_config.items():
        assert cfg["num_devices"] >= 0, name
        assert abs(sum(cfg["safe"]) - 1.0) < 1e-9, name
        # three DVFS options are sampled per core without replacement
        assert len(cfg["voltage_frequencies"]) >= 3, name
        lo, hi = cfg["num_acceptable_task"]
        assert 1 <= lo < hi <= len(kinds) + 1, name
        assert cfg["maxQueue"] >= 1, name
    assert sum(c["num_devices"] for c in devices_config.values()) >= 1


def test_environment_config():
    assert environment_config["scheduler_type"] in SCHEDULERS
    assert environment_config["multi_agent"] >= 1
    assert environment_config.get("max_iterations") is None  # default stays open-ended
    assert learning_config["rewardSetup"] in range(1, 8)
