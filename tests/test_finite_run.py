"""Finite-run integration test.

The simulation is started in a separate interpreter with a hard timeout so a
regression in the stopping/shutdown logic fails the test instead of hanging it.
Uses 2 workers, a 4-job synthetic workload and temporary data/output paths.
"""
import os
import subprocess
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = textwrap.dedent('''
    import os, sys
    sys.path.insert(0, {root!r})
    import torch.multiprocessing as mp
    from configs import environment_config, jobs_config, learning_config
    from data.gen import Generator

    if __name__ == "__main__":
        mp.set_start_method("spawn")
        out = {out!r}
        Generator.devices_path = os.path.join(out, "res", "devices.csv")
        Generator.job_path = os.path.join(out, "res", "jobs.csv")
        Generator.tasks_path = os.path.join(out, "res", "tasks.csv")
        jobs_config["num_jobs"] = 4
        environment_config.update(multi_agent=2, display=False,
                                  scheduler_type={scheduler!r})
        learning_config["result_plot_path"] = os.path.join(out, "results", "result.png")
        learning_config["result_time_plot"] = os.path.join(out, "results", "time.png")

        from environment.env import Environment
        env = Environment()
        env.run(max_iterations=25)
        alive = [w.name for w in env.workers if w.is_alive()]
        print("ITERATIONS", env.iterations_run)
        print("ALIVE", alive)
        env.manager.shutdown()
''')


def _run(tmp_path, scheduler):
    script = tmp_path / "run_sim.py"
    script.write_text(SCRIPT.format(root=ROOT, out=str(tmp_path), scheduler=scheduler))
    return subprocess.run([sys.executable, str(script)], cwd=str(tmp_path),
                          capture_output=True, text=True, timeout=180)


def test_finite_run_stops_and_saves(tmp_path):
    proc = _run(tmp_path, "offline")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "ITERATIONS 25" in proc.stdout
    assert "ALIVE []" in proc.stdout
    assert (tmp_path / "results" / "result.png").exists()
    assert (tmp_path / "results" / "time.png").exists()
    assert "Traceback" not in proc.stderr, proc.stderr[-3000:]
    assert "Caught an unexpected exception" not in proc.stdout
    assert "Could not save logs" not in proc.stdout


def test_finite_run_heuristic(tmp_path):
    proc = _run(tmp_path, "heuristic")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "ITERATIONS 25" in proc.stdout and "ALIVE []" in proc.stdout


def test_main_rejects_bad_iterations():
    proc = subprocess.run([sys.executable, os.path.join(ROOT, "main.py"), "--iterations", "0"],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2
    assert "--iterations must be a positive integer" in proc.stderr
