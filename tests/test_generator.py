import os

import networkx as nx

from configs import devices_config
from data.gen import Generator


def test_generate_jobs_small_workload_and_dag_consistency(tmp_resources):
    # num_jobs < 10 used to raise ZeroDivisionError in the progress printout
    jobs, tasks = Generator.generate_jobs()
    assert len(jobs) == 4
    assert os.path.exists(Generator.job_path) and os.path.exists(Generator.tasks_path)

    by_id = {t["id"]: t for t in tasks}
    assert len(by_id) == len(tasks)  # unique task ids across jobs
    g = nx.DiGraph()
    for t in tasks:
        g.add_node(t["id"])
        for p in t["predecessors"]:
            assert by_id[p]["job_id"] == t["job_id"]
            assert t["id"] in by_id[p]["successors"]
            g.add_edge(p, t["id"])
    assert nx.is_directed_acyclic_graph(g)
    for job in jobs:
        assert job["task_count"] == len(job["tasks_ID"])


def test_loaded_tasks_have_live_state(tmp_resources):
    tasks = Generator.get_tasks()
    jobs = Generator.get_jobs()
    assert sum(j["task_count"] for j in jobs) == len(tasks)
    for t in tasks:
        assert t["pred_count"] == len(t["predecessors"])
        assert t["live_state"]["chosen_device_type"] is None


def test_missing_tasks_csv_regenerates_both_files(tmp_resources):
    Generator.generate_jobs()
    os.remove(Generator.tasks_path)
    tasks = Generator.get_tasks()
    jobs = Generator.get_jobs()
    task_ids = {t["id"] for t in tasks}
    assert {tid for j in jobs for tid in j["tasks_ID"]} == task_ids


def test_existing_csvs_are_not_overwritten(tmp_resources):
    Generator.generate_jobs()
    Generator.generate_devices()
    before = {p: os.path.getmtime(p) for p in
              (Generator.job_path, Generator.tasks_path, Generator.devices_path)}
    Generator.get_jobs(); Generator.get_tasks(); Generator.get_devices()
    after = {p: os.path.getmtime(p) for p in before}
    assert before == after


def test_device_generation(tmp_resources):
    devices = Generator.get_devices()
    expected = sum(c["num_devices"] for c in devices_config.values())
    assert len(devices) == expected
    for d in devices:
        assert d["type"] in devices_config
        assert len(d["voltages_frequencies"]) == d["num_cores"]
        for core in d["voltages_frequencies"]:
            assert len(core) == 3
            for freq, volt in core:
                assert freq > 0 and volt > 0
        assert d["is_safe"] in (0, 1)
