<div align="center">

# SchEdge

**A research simulator for online task scheduling across heterogeneous IoT–edge environments.**

[Paper](https://doi.org/10.1109/ICEE67339.2025.11213630) · [Preprint](https://arxiv.org/abs/2504.04555) · [Related DARTS implementation](https://github.com/ICPS-KNTU/Task-Scheduling-DARTS) · [MIT License](LICENSE)

</div>

SchEdge provides a Python-based experimental environment for studying how scheduling decisions play out when tasks arrive over time, depend on other tasks, and compete for heterogeneous computing resources. It brings together task/DAG generation, device models, scheduling strategies, simulation state, and result visualization in one research codebase.

<p align="center">
  <img src="arch.png" alt="SchEdge simulator architecture" width="850" />
</p>

> **Scope.** SchEdge is a research prototype for experiments, not a production scheduler or a validated benchmark suite. Scheduler implementations have different maturity levels; see [Implementation status](#implementation-status) before using a mode for an experiment.

## At a glance

| Research concern | What the repository models |
| --- | --- |
| Workloads | Jobs composed of dependency-constrained tasks (DAGs), introduced in windows |
| Infrastructure | IoT devices, mobile edge computing (MEC), and optional cloud resources |
| Processing | Device/core choices, frequency–voltage configurations, queues, and execution-time/energy calculations |
| Constraints | Task/device compatibility, safety attributes, battery state, and queue conditions |
| Scheduling | Offline, heuristic, evolutionary, online neural, and DRL scheduler classes |
| Observation | Per-task/job logs and code for timing, reward, energy, failure, and resource-use plots |

The simulator is especially useful for exploring **trade-offs between execution time, energy consumption, and feasibility constraints** under a configurable workload. The presence of a scheduler class does *not* imply that every mode is ready to train or reproduce a published result without further setup.

## Quick start

**Requirements:** Python 3 and a working PyTorch installation. The original code uses `torch.multiprocessing`; a local Linux environment is the most straightforward starting point. Exact Python/PyTorch versions have not been pinned or verified for this repository.

```bash
git clone https://github.com/ali-hamedi/SCHEDGE.git
cd SCHEDGE

python -m venv .venv
source .venv/bin/activate

python -m pip install -r requirments.txt
python -m pip install networkx matplotlib seaborn

python main.py
```

The additional install command is deliberate: `data/gen.py` imports `networkx`, and `environment/env.py` imports `matplotlib` and `seaborn`, but the checked-in `requirments.txt` currently lists only `numpy`, `pandas`, and `torch`.

On Windows, activate the virtual environment with its platform-specific command. Since the runner creates multiple worker processes with the `spawn` start method, run it from a normal terminal rather than an interactive notebook.

**Important:** The current `Environment.run()` uses an open-ended `while True` loop. There is no built-in “run N episodes and exit” setting in this checkout. Stop a local run manually (for example with `Ctrl+C`) after collecting sufficient observations; outputs and worker shutdown should be checked. This code has not been executed as part of this documentation review.

### Where data comes from

On startup, the generator loads CSV datasets from `data/resources/` and generates missing data using the values in `configs.py`. Workload generation creates job DAGs, their tasks, and their predecessor/successor lists; device generation creates heterogeneous device descriptions.

To regenerate the input CSVs deliberately (overwriting existing generated data):

```bash
python -c "from data.gen import Generator; Generator.generate_devices(); Generator.generate_jobs()"
```

The following files are the expected generated inputs:

```text
data/resources/
├── scattered_devices.csv
├── jobs.csv
└── tasks.csv
```

## Running an experiment

### 1. Choose a scheduling strategy

Edit **`environment_config` in `configs.py`**. The selector is *not* in `learning_config`.

```python
environment_config = {
    "scheduler_type": "offline",  # offline | heuristic | evolutionary | online | drl
    "multi_agent": 16,
    "time_out_counter": 100,
    "window": {"size": 15, "max_jobs": 3, "clock": 10},
    "display": True,
}
```

For an initial source-level exploration, start with the default `offline` strategy. The heuristic and evolutionary modes are also connected to the environment runner. See the status notes below before using `online` or `drl`.

### 2. Configure workload and hardware

The main configuration objects are:

| Configuration | Examples of supported parameters |
| --- | --- |
| `jobs_config` | Number of jobs, DAG depth/size, deadlines, task kinds, computational load, input/output sizes |
| `devices_config` | IoT/MEC/cloud device counts, cores, frequency–voltage pairs, battery capacity, safety, accepted task kinds |
| `environment_config` | Scheduler selector, worker count, task-arrival window, display, timeouts |
| `learning_config` | Reward form and weights, optional model-related parameters, output paths |

**Checked-in defaults:** `num_jobs=100`; two IoT devices, one MEC device, no cloud device; `scheduler_type="offline"`; `multi_agent=16`. A model of cloud devices exists, but the default device count is zero.

Changes to generation parameters do not automatically replace existing input CSVs. Regenerate the datasets when necessary.

### 3. Run and inspect artifacts

```bash
python main.py
```

The code includes output routines for:

- `results/result.png` — panels intended for reward, timing, energy, failure categories, device usage, and optional path-history visualization.
- `results/time.png` — simulator iteration timing.

Images currently tracked in this repository illustrate the project's plotting output. **They are not evidence that the checked-in code, with any arbitrary scheduler setting, will reproduce them unchanged.**

<p align="center">
  <img src="results/result.png" alt="Example SchEdge metrics and evaluation plots" width="780" />
</p>

### 4. Make a comparison reproducible

If you use SchEdge in an experiment, record at least the following:

1. Exact repository commit and Python/package versions.
2. Full `configs.py` settings, including the selected scheduler and reward weights.
3. Generated CSV inputs or a reproducible procedure and all random seeds.
4. Number of iterations actually executed and the termination method.
5. Summary metrics and the raw data from which each plotted result was produced.
6. Any source modifications required to enable the experimental mode.

The repository currently does **not** provide a one-command, seed-controlled benchmark harness or a verified reproduction recipe for every reported research result.

## How the simulator is organized

```text
SCHEDGE/
├── configs.py                 # Workloads, devices, simulator and learning settings
├── main.py                    # Starts the multiprocessing environment
├── data/
│   └── gen.py                 # Generates / loads device, job, and task CSVs
├── environment/
│   ├── env.py                 # Simulation runner, scheduler selection, plotting
│   ├── state.py               # Jobs, queues, task lifecycle, shared state
│   ├── pre_processing.py      # Ready-task processing and job assignment
│   ├── window_manager.py      # Windowed task arrivals
│   └── util.py                # Features, time/energy models, rewards
├── model/
│   ├── agent.py               # Worker process handling job/task scheduling
│   └── schedulers.py          # Scheduling strategy implementations
├── results/                  # Example plots
├── arch.png                   # Architecture diagram
├── requirments.txt            # Current dependency list (historical spelling)
└── LICENSE
```

A typical execution path is:

`Generate/load jobs and devices → advance task-arrival window → identify ready tasks → select a scheduler action → apply constraints and update execution state → collect observations`.

The generated jobs contain DAG dependencies; tasks become eligible as their predecessors complete. Device configurations include CPU-core choices and multiple voltage/frequency options, and the utility functions estimate execution time and energy for these choices.

## Implementation status

This section describes the **current code**, rather than all intended capabilities discussed in the associated paper.

| Strategy or feature | Current source-level status |
| --- | --- |
| Offline scheduler | Implemented and selected by default in `Environment.run()` |
| Heuristic scheduler | Class implemented and selectable; chooses a candidate using time, energy, and penalties |
| Evolutionary scheduler | Class implemented and selectable; uses a small genetic search per scheduling decision |
| Online neural scheduler | Experimental scaffold; action decoding returns placeholder frequency/voltage values and the update method is empty |
| DRL scheduler | Requires a model implementing the expected interface; the runner currently supplies `model=None` |
| Multi-process agents | Implemented using `torch.multiprocessing` and shared state |
| Dynamic topology | Configuration and generation scaffolding exist, but automatic device join/leave behavior is not wired into the main loop in this checkout |
| Automated completion | Not implemented in the main loop; runs until interrupted or an error occurs |

Treat the non-default paths as **extension points**, not polished APIs. Before presenting experimental comparisons as reproducible results, verify the specific branch and implementation used to produce them.

## Research and citation

SchEdge accompanies the publication:

**Ali Hamedi, Amirali Ghaedi, Amin Soltanbeigi, and Athena Abdi.**  
*SchEdge: A Dynamic, Multi-agent, and Scalable Scheduling Simulator for IoT Edge.*  
33rd Iranian Conference on Electrical Engineering (ICEE), 2025.

- [Conference DOI](https://doi.org/10.1109/ICEE67339.2025.11213630)
- [arXiv preprint](https://arxiv.org/abs/2504.04555)
- [Related DARTS source repository](https://github.com/ICPS-KNTU/Task-Scheduling-DARTS)

```bibtex
@inproceedings{hamedi2025schedge,
  title     = {SchEdge: A Dynamic, Multi-agent, and Scalable Scheduling Simulator for IoT Edge},
  author    = {Hamedi, Ali and Ghaedi, Amirali and Soltanbeigi, Amin and Abdi, Athena},
  booktitle = {2025 33rd Iranian Conference on Electrical Engineering (ICEE)},
  year      = {2025},
  doi       = {10.1109/ICEE67339.2025.11213630}
}
```

## Limitations and contributions

This is an experimental academic codebase. Its source currently has limited dependency pinning, no dedicated automated test suite in the repository tree, and partially implemented scheduling modes. Changes to multiprocessing behavior or shared-state handling should be tested carefully.

Useful contributions include a reproducible smoke test, explicit termination criteria, dependency pinning, scheduler-mode validation, stronger test coverage, and a consistent results export format. Open an issue describing the proposed change before large refactors.

## License

Released under the [MIT License](LICENSE). For reuse in research, please cite the publication above in addition to following the license terms.
