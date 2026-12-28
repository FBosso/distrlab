# distrlab: step-by-step implementation handoff

Date: 2026-12-05. Repository: https://github.com/FBosso/distrlab. State analysed: commit `2198b25`.

Words used in this file:

- **Owner**: the human maintainer of distrlab. The owner approves each step.
- **Agent**: the coding agent that does the work.
- **User**: a person who will use distrlab for their own project.

---

## 0. For the owner: how to use this file

1. Save it as `PLAN.md` in the repository root and commit it.
2. First prompt:
   > Read PLAN.md. Follow the working rules in section 1. Do step 0.1 only, then stop.
3. Review the result. Do the owner check if the step has one. Merge the branch.
4. Next prompt:
   > Step 0.1 is accepted. Mark it DONE. Do step 0.2 only, then stop.

If your agent reads an instruction file (`AGENTS.md`, `CLAUDE.md`), add this line to it:
`Always follow the working rules in PLAN.md, section 1.`

---

## 1. Working rules for the agent (mandatory)

1. **Do one step for each request. Then stop.** Do not start the next step, also if it looks small.
2. At the start, read sections 1, 2 and 3. Take the step that the owner names. If the owner names none, take the first `TODO` step and say which one. Do not skip steps.
3. Before you edit, write: the step ID, the files you expect to change, and each conflict you see between this file and the code. If there is a conflict, ask and wait.
4. **Do only what the step says.** Section 5 (R1 to R13) describes the final design. Do not build parts of it before a step asks for them.
5. If you find another problem, add it to the log (section 10). Do not repair it.
6. For a bug, write the test first. Show that it fails, change the code, show that it passes.
7. Run each check in the step. Report the real output. If you cannot run a check (no cluster, no GPU, no network), write `NOT VERIFIED` and the reason. Never report success for a check that you did not run.
8. Do not delete or weaken a test to make it pass.
9. Git: one branch for each step (`step/<id>-<short-name>`). Commit there. Do not push, merge, push tags or publish packages without approval from the owner.
10. At a **decision gate**, ask the owner. Do not choose for the owner.
11. If a step is too large for one easy review, propose a split and wait.
12. At the end, set the step to `REVIEW` in the progress table. Only the owner sets `DONE`.

**Report at the end of each step:**

```text
Step: <id and title>
Changed: <files, one line each>
Checks run: <command -> result>
NOT VERIFIED: <items, or "none">
Owner must do: <actions, or "nothing">
Questions / new log entries: <items, or "none">
```

---

## 2. Progress

Status values: `TODO`, `REVIEW`, `DONE`. "Cluster" means that the owner must do a check on the real cluster.

| Step | Title | Owner action | Status |
|---|---|---|---|
| 0.1 | Baseline and smoke test | approve tag | DONE |
| 0.2 | Automatic tests in CI | push branch | DONE |
| 0.3 | A failed job reports failure | cluster | DONE |
| 0.4 | Safe snapshots | | DONE |
| 0.5 | Code in a named package | | DONE |
| 0.6 | Correct version limits | | DONE |
| 0.7 | Settings for each node | cluster | DONE |
| **G0** | **Gate: Phase 0 accepted; decisions D1, D2** | decide | DONE |
| 1.1 | Library skeleton | | DONE |
| 1.2 | Distributed setup in the library | | DONE |
| 1.3 | Task interface and training loop | | DONE |
| 1.4 | Distributed checkpoints | answer question | DONE |
| 1.5 | `single` strategy and `distrlab run` | | DONE |
| 1.6 | First release | publish | DONE |
| **G1** | **Gate: Phase 1 accepted; owner supplies `pbs_info.txt`** | supply file | DONE |
| 2.1 | Cluster file format | review format | DONE |
| 2.2a | Cluster questions, manual entry (`distrlab cluster add`) | try it | REVIEW |
| 2.2b | Cluster detection and collect script | cluster | TODO |
| 2.3 | PBS script generation (dry run) | read script | TODO |
| 2.4 | Node launcher | | TODO |
| 2.5 | Submission and run directory | cluster | TODO |
| 2.6 | Resume | cluster | TODO |
| 2.7 | Nodes with different shapes (PBS) | cluster, if possible | TODO |
| 2.8 | Slurm adapter | find tester | TODO |
| 2.9 | Scheduler tests in containers | approve image | TODO |
| 2.10 | The project's own metrics | try it | TODO |
| **G2** | **Gate: Phase 2 accepted; decision D3** | decide | TODO |
| 3.1 | Copier template and `distrlab new` | | TODO |
| 3.2 | Components chosen by the user | | TODO |
| 3.3 | Example data shapes | | TODO |
| 3.4 | Interactive questions | try it | TODO |
| 3.5 | CI for generated projects | | TODO |
| 3.6 | Documentation and release 0.2 | external tester, publish | TODO |
| **G3** | **Gate: Phase 3 accepted** | | TODO |
| 4.1 | FSDP strategy | | TODO |
| 4.2 | Mixed precision, accumulation, clipping | | TODO |
| 4.3 | Walltime guard and resubmission | cluster | TODO |
| 4.4 | Export | | TODO |
| **G4** | **Gate: real multi-node GPU test** | cluster | TODO |
| 5.x | Comfort functions (owner selects each one) | select | TODO |

---

## 3. Context

### C1. Goal

Change distrlab from a template that users edit by hand into an installable framework
(uv and pip). A command asks questions, like the Nuxt project creator. From the answers, it
creates a project that is ready for distributed training, with the model structure that
the user wants (for example `backbone`, `manifold`, `head`). The user writes only the
components. The training loop, distribution and job submission work without edits.

distrlab **is** a project generator plus a small HPC runtime.
distrlab **is not** a new deep learning framework or a cluster manager.

Assessment: the idea is valid if the scope stays narrow.

**Success measure:** a new user goes from `uvx distrlab new` to a running multi-node job in
15 minutes, and does not edit a shell script.

### C2. The repository at commit `2198b25`

```text
config/            Hydra tree: config.yaml, experiment/, component/<name>/
src/main.py        entry point (Hydra)
src/trainer.py     DDP loop, resume, metrics CSV and plot, best snapshot
src/utils.py       device, DDP setup, object construction
src/models/        component_1 -> component_2 -> component_3, loss
src/datasets/      synthetic dataset and collate function
src/train_multi_node.sh   PBS + pbsdsh + torchrun launcher
pyproject.toml, uv.lock
```

Preserve these behaviours: runs with no real data; resume; `metrics.csv` and
`metrics.png`; best snapshot; device-independent setup; the `collate` and
`train_val_split` extension points.

Quickstart: `uv sync`, then `uv run torchrun --standalone --nproc_per_node=1 src/main.py`.

### C3. Facts and unknowns

Confirmed by the owner:

- The cluster reports `pbs_version = 2024.1.3.20250423045815` (PBS Professional 2024.1.3). It is not Torque.
- The training loop is written in native PyTorch.

Not confirmed. Do not assume these:

- Queue names, node resources and module names. The values in `train_multi_node.sh` are marked `EDIT ME` and are examples.
- Whether `pbsdsh` returns the exit status of the remote task on this cluster.
- Whether compute nodes have internet access, and which paths are shared.
- NCCL and multi-node GPU behaviour. All tests so far ran on CPU.

Command for the owner at gate G1 (it only reads data; remove user and host names before you share the file):

```bash
{ qstat --version; qstat -Q; qstat -Qf; pbsnodes -aSj; } > pbs_info.txt 2>&1
```

### C4. Decisions

Made: native PyTorch behind a backend interface. PBS Professional / OpenPBS syntax; Torque is out of scope.

D1 and D2 were decided by the owner on 2026-12-22, as recommended. D5 is decided too. For the
others, the recommendation is not yet a decision:

| ID | Question | Recommendation | Ask before |
|---|---|---|---|
| D1 | Config system | Keep Hydra | 1.1 |
| D2 | Training loop in the library, or copied into each project | Library, with an `eject` command | 1.1 |
| D5 | Cluster values | Decided by the owner on 2026-12-28: no queue name, node size, time limit, module or profile is built into the library or the template. `distrlab cluster add` detects what it can, asks the rest, and writes the user's cluster file | 2.1 |
| D3 | TensorFlow support | No | 3.1 |
| D4 | JAX support | Later, only if users ask | Phase 6 |

### C5. Known problems

**Confirmed.** P1 to P3 were reproduced on CPU with the locked versions (torch 2.13.0).
The P1 test used stand-in cluster commands, not a real cluster. P4 was checked in the
PyTorch sources.

| ID | Problem | Evidence | Step |
|---|---|---|---|
| P1 | A failed job reports success: the script ends with a bare `wait`, which returns 0. | Both node launches failed; script exit code 0. | 0.3 |
| P2 | A damaged snapshot restarts training from zero: a bare `except:` prints "Snapshot not found" and the run overwrites the file. | Truncated `snapshot.pt`: restart at epoch 1; `metrics.csv` got epochs 1,2,1,2,3. | 0.4 |
| P3 | An installed Hugging Face `datasets` library hides `src/datasets/`. | `Error locating target 'datasets.mock.MockDataset'` | 0.5 |
| P4 | `torch>=2.4` is too low. `torch.accelerator` first appears in 2.6; `current_accelerator(check_available=...)` in 2.7. | PyTorch sources at tags v2.4.0 to v2.7.0. | 0.6 |

**Found by reading the code, not run:**

| ID | Problem | Step |
|---|---|---|
| P5 | GPU count comes from `nvidia-smi` on the head node only. Other nodes can get the wrong count; CPU-only nodes fail. | 0.7 |
| P6 | `MASTER_PORT=29500` is fixed. Two jobs on a shared node can collide. | 0.7 |
| P7 | `$HYDRA_OVERRIDES` goes through `qsub -v` and is parsed again by `bash -lc`. Spaces, quotes or commas can break it. | 0.7, 2.5 |
| P8 | `torch.save` writes directly to the final file. A job killed during a save can leave a partial file (then P2 occurs). | 0.4 |
| P9 | Snapshot load uses `fsspec`, save does not. Remote paths do not work for save. | 1.4 |
| P10 | Resume needs the old run directory. The README says that resume is automatic. | 2.6 |
| P11 | `hydra-core` has no upper limit. Hydra 1.4 (release candidate) has breaking changes: `instantiate()` without an execution whitelist warns in 1.4 and fails in 1.5. | 0.6 |
| P12 | `model.py` is fixed at three stages. | 3.2 |

---

## 4. Steps

### Phase 0: repair the template

#### Step 0.1: baseline and smoke test

Goal: a test that proves the present behaviour, before any repair.

- Run the quickstart. Report the result.
- Add pytest as a development dependency.
- Add `tests/test_smoke.py`: train 2 epochs with 1 process and with 2 processes into a temporary directory (`hydra.run.dir=<tmp>`, `MPLBACKEND=Agg`). Assert: exit code 0; `snapshot.pt`, `best_snapshot.pt` and `metrics.csv` exist; the CSV has epochs 1 and 2.
- Ask the owner to approve the tag `template-v0.1` on the present main commit, so that present users keep this state.

Check: `uv run pytest -q` passes.
Do not change files in `src/` or `config/`.

#### Step 0.2: automatic tests in CI

- Add a GitHub Actions workflow for pushes and pull requests: install, `uv run pytest -q`, `bash -n` on shell scripts.
- If the PyTorch install is too large for CI, use the CPU build in CI only. Do not change how users resolve dependencies without approval.

Check: the same commands pass locally. After the owner pushes, the workflow passes.

#### Step 0.3: a failed job reports failure (P1)

- Test first: `tests/test_pbs_script.py` runs `src/train_multi_node.sh` with stand-in `pbsdsh`, `nvidia-smi` and `module` commands. Cases: all nodes succeed -> exit 0; one node fails -> not 0; one node writes no status -> not 0. The two failure cases must fail on the present script.
- For these tests, use a temporary `PBS_O_WORKDIR` with its own `.venv/bin/activate`, and a stand-in `torchrun`. The script uses `bash -lc`, and a login shell can reset `PATH`, so set the stand-in path in that `activate` file.
- Each node writes its exit code to `$RUN_DIR/node_<i>.exit`. Create `RUN_DIR` first. Capture the code so that `set -e` cannot skip the write.
- After `wait`, the head node exits with a failure if a file is missing or is not 0.
- Do not depend only on the exit status of `pbsdsh`.

Reproduce P1 by hand (from the repository root, after `uv sync`):

```bash
mkdir -p /tmp/stubs
printf '#!/bin/bash\nexit 1\n' > /tmp/stubs/pbsdsh
printf '#!/bin/bash\necho GPU0\n' > /tmp/stubs/nvidia-smi
chmod +x /tmp/stubs/*
printf 'nodeA\nnodeB\n' > /tmp/nodefile
PBS_O_WORKDIR=$PWD PBS_NODEFILE=/tmp/nodefile PATH=/tmp/stubs:$PATH \
  bash -c 'module(){ :; }; export -f module; bash src/train_multi_node.sh'; echo "exit=$?"
```

Before the repair it prints `exit=0`. After the repair it must not be 0.

Check: all tests pass.
Owner check (cluster, after you set the `EDIT ME` lines):

```bash
qsub -v experiment=does_not_exist src/train_multi_node.sh   # must fail
qsub src/train_multi_node.sh                                # must succeed
qstat -x -f <jobid> | grep Exit_status
```

If job history is off, read the job logs in `src/hpc_logs/`.

#### Step 0.4: safe snapshots (P2, P8)

- Test first: after you truncate `snapshot.pt`, a new run must exit with a failure, name the file in the message, and leave `snapshot.pt` and `metrics.csv` unchanged.
- No snapshot file: start from zero. File exists but cannot load: stop with an error. Remove the bare `except:`.
- Apply the same rule to the metrics history: "no file" and "cannot read" are different.
- Save `snapshot.pt` and `best_snapshot.pt` to a temporary file in the same directory, then `os.replace` (local paths).

Reproduce P2 by hand:

```bash
export MPLBACKEND=Agg
uv run torchrun --standalone --nproc_per_node=1 src/main.py trainer_config.max_epochs=2 hydra.run.dir=outputs/r2
truncate -s 100 outputs/r2/snapshot.pt
uv run torchrun --standalone --nproc_per_node=1 src/main.py trainer_config.max_epochs=3 hydra.run.dir=outputs/r2
cat outputs/r2/metrics.csv
```

Before the repair, the second run starts again at epoch 1 and reports success.

Check: all tests pass, and a run with a good snapshot still continues at the next epoch.

#### Step 0.5: code in a named package (P3)

This layout was tried on 2026-12-05: it trained with 2 processes while Hugging Face `datasets` was installed.

- Move `main.py`, `trainer.py`, `utils.py`, `models/`, `datasets/` to `src/example_project/`. Add `__init__.py` to each package folder.
- Use absolute imports (`from example_project.utils import ...`).
- In `main.py`: `config_path="../../config"`.
- In `config/component/*/*.yaml`: `_target_: example_project.models...` and `example_project.datasets...`.
- In `pyproject.toml`: add `[build-system]` (hatchling) and `[tool.hatch.build.targets.wheel]` with `packages = ["src/example_project"]`. Update the lock file.
- Start the program as a module: `torchrun ... -m example_project.main`.
- Update the job script, the tests, `README.md` and `src/README.md`.

Check: all tests pass. Then:

```bash
uv pip install datasets
MPLBACKEND=Agg uv run --no-sync torchrun --standalone --nproc_per_node=1 -m example_project.main trainer_config.max_epochs=1
uv sync        # removes the extra library
```

The training must complete. The locked torch and hydra-core versions must not change.

#### Step 0.6: correct version limits (P4, P11)

- Set `torch>=2.7` and `hydra-core>=1.3,<1.4`. Keep the Python limit. Run `uv lock`.

Check: `uv lock --check` and all tests pass. Also run the smoke test with torch 2.7 if you can install it; if not, report `NOT VERIFIED`. (The floor of 2.7 comes from the API sources, not from a test run.)

#### Step 0.7: settings for each node (P5, P6, P7)

- Each node counts its own GPUs. A node with no GPU starts 1 CPU process.
- Derive `MASTER_PORT` from the number at the start of `PBS_JOBID`, in the range 20000 to 39999. Allow an override.
- Protect `HYDRA_OVERRIDES` from the second shell parse (for example, write the node command to a script file). Document that `qsub -v` splits values at commas. Step 2.4 removes this limit.
- Extend the script tests: different GPU counts for each stand-in node; an override with a space and a quote.

Check: all tests pass.
Owner check (cluster): a 2-node job trains. The log shows the GPU count of each node and the port.

### Gate G0

The owner accepts Phase 0 and answers D1 and D2.

### Phase 1: the library

#### Step 1.1: library skeleton

```text
pyproject.toml           project "distrlab"
src/distrlab/
examples/basic/          the present template: pyproject.toml, config/, src/example_project/, job script
tests/
```

- The example depends on `distrlab` through an editable path or a uv workspace.
- `distrlab[torch]` installs torch. The base package does not.
- No change in behaviour.

Check: all tests pass from the new locations. `import distrlab` works in an environment without torch.

#### Step 1.2: distributed setup in the library

- Move device selection and process group setup and teardown to `distrlab.backends.torch`.

Check: all tests pass; a unit test covers device selection on CPU.

#### Step 1.3: task interface and training loop

- First add an optional `trainer_config.seed`. With `seed=0` and `data_loader_workers=0`, record `metrics.csv` for 1 and 2 CPU processes.
- Define `Task` (design R7). Move the loop to `distrlab.engine`. The example gets a `task.py`.
- Construction order: build model -> apply strategy -> build optimizer -> build scheduler -> load checkpoint. FSDP needs this order later.
- Keep all behaviours of C2 and the Phase 0 snapshot rules.

Check: all tests pass, and the seeded metrics are equal to the recorded values.

#### Step 1.4: distributed checkpoints

Question for the owner before you start: must old `snapshot.pt` files stay loadable?

- Use PyTorch Distributed Checkpoint (DCP). All ranks take part in save and load.
- Write to a temporary directory, rename, then update the `latest` pointer.
- Save model, optimizer, scheduler, epoch, best metric and the random state of each rank. Keep the last K and the best.
- A checkpoint that exists but cannot load stops the run.
- Load and save must support the same kinds of paths (P9).

Check, on CPU:
- Save with 2 processes, load with 1 and with 3. Before the load, give the model different weights, so that the test can fail.
- With a seed, an interrupted and resumed run gives the same metrics as an uninterrupted run.
- A failure between write and rename leaves the previous checkpoint usable.

#### Step 1.5: `single` strategy and `distrlab run`

- `strategy: single`: no process group, no wrapper, no collective calls.
- `distrlab run [-n N] [overrides]` starts the training on this machine (use `torchrun` for N > 1).

Check: the example trains with `single`, and with `ddp` and `-n 2`.

#### Step 1.6: first release

- Prepare metadata, README and changelog. Run `uv build`. Install the wheel in a clean environment and test it.
- Check that the name `distrlab` is still free on PyPI (it was on 2026-12-05).
- **Stop before you publish.** The owner publishes or approves.

### Gate G1

The owner accepts Phase 1 and supplies `pbs_info.txt` (C3).

### Phase 2: cluster files and submission

#### Step 2.1: cluster file format

- Schema and validation for the file in design R5. A node group can have extra resources (for example memory or GPU type).
- Profile names, queues and sizes come from the file only. The library has no predefined values (D5).
- Resolution: profile, then command line overrides (`--nodes`, `--walltime`, `--queue`). Search the project `clusters/` first, then `~/.config/distrlab/clusters/`.
- No command and no submission in this step. Users do not have to write a cluster file by hand: step 2.2a creates it.

Check: unit tests for wrong input and for the order of overrides, with several different made-up clusters.
Owner check: the format can describe your cluster and clusters unlike it.

#### Step 2.2a: cluster questions, manual entry

- `distrlab cluster add` asks questions and writes a cluster file. A separate prompt flow (for example `questionary`); it works without torch.
- The user can always type every value: scheduler, queues, profile names, number of nodes, GPUs and CPUs per node, walltime, setup commands. This needs no access to a cluster. The user can add more than one profile.

Check: scripted answers give the expected file, which step 2.1 loads.
Owner check: create a file for your cluster by hand.

#### Step 2.2b: cluster detection and collect script

- A shell script (no Python, no installation) runs read commands only (`qstat`, `pbsnodes`, later `sinfo`), removes user names and writes one file. It knows the output format of each scheduler.
- On the cluster, `distrlab cluster add` runs this script itself. Elsewhere, the user runs the script on the cluster, copies the file and passes it: `distrlab cluster add --from <file>`.
- `distrlab cluster detect` only shows what was found: scheduler, queues that the user can use, node sizes, the GPU resource name, maximum walltime.
- Detected values are choices or defaults in the questions of step 2.2a. The user can change each one. If detection fails or is incomplete, the user types the value.
- Schedulers can need slightly different questions. Every word, question and example shown must fit the scheduler that the user chose.
- PBS now. The Slurm reader comes with step 2.8.

Check: parser tests with made-up scheduler output of different shapes (remove personal and company data from real output before you use it in a test); `--from` with such a file gives the expected cluster file.
Owner check (cluster): run the collect script and `distrlab cluster add`, and compare the detected values with what you know.

#### Step 2.3: PBS script generation (dry run)

- Scheduler interface and PBS adapter (design R5). `distrlab submit --dry-run` prints the script.
- Support `extra_directives` and a custom script template for each cluster.
- Choose the cluster file: with one file, use it; with several, the user names one with `--cluster`. A name found in the project wins over the same name in the home folder.

Check: saved reference scripts for 1 node, 2 equal nodes and 2 node groups; `bash -n` on each.
Owner check: read one script for your cluster.

#### Step 2.4: node launcher

- `python -m distrlab.launch.node`: count local GPUs, set the port, start `torchrun`, write `node_<rank>.exit`.

Check: on localhost, two launchers with 1 and 2 processes form a group of 3. A failed training gives a status that is not 0.

#### Step 2.5: submission and run directory

- Implement the flow in design R6. Overrides travel in the frozen `config.yaml`.
- Keep the old job script until the owner check passes. Then remove it.

Check: tests with a stand-in `qsub`.
Owner check (cluster): 1 node, 2 nodes, and one job that must fail.

#### Step 2.6: resume (P10)

- `distrlab resume <run_id>` submits again with the same frozen config and run directory. Correct the README text.

Check: local test.
Owner check (cluster): stop a job with `qdel` after one epoch, resume, and confirm that it continues.

#### Step 2.7: nodes with different shapes (PBS)

- Join node groups with `+` in `select` (design R8). Print the warnings listed there.
- The Slurm adapter must give a clear "not supported yet" error.

Check: reference scripts and launcher test.
Owner check: one mixed job, if the cluster has two node types.

#### Step 2.8: Slurm adapter

- Script generation, submission and node information for Slurm, also in the collect script of step 2.2b.
- Adapt the questions of `cluster add` to Slurm, and the file format if needed: "partition" instead of "queue", QOS (required on some clusters), and time limits with days (`2-00:00:00`).

Check: reference scripts. Report `NOT VERIFIED` on real Slurm until someone tests it there.

#### Step 2.9: scheduler tests in containers

- Find Slurm and OpenPBS container images. A candidate is `kwwette/testing-batch-system`. Examine it, then ask the owner before you depend on it.
- Test submission, success and failure.

Check: the tests pass in CI. OpenPBS is not PBS Professional 2024.1.3, so the real cluster test stays necessary.

#### Step 2.10: the project's own metrics

- Today the engine reads only `loss` from `validation_step` and ignores the other values.
- Average every returned value over all processes, weighted by sample count. Show them in the terminal, `metrics.csv` and `metrics.png`.
- A config setting names the metric that picks the best checkpoint, and whether higher or lower is better. Default: the lowest `loss`.
- A resumed run keeps the metric history and the best value. A `metrics.csv` from before this step still loads.
- A metric that needs all predictions together (for example F1) is not part of this step.

Check, on CPU: a task with an extra metric gives the same values with 1 and 2 processes; with "higher is better", the best checkpoint is the one with the highest value, also after a resume.
Owner check: add a metric to your task and train.

### Gate G2

The owner accepts Phase 2 and answers D3.

### Phase 3: the project creator

#### Step 3.1: Copier template and `distrlab new`

- `copier.yml` in the repository root with `_subdirectory: template`. Include the answers file template `{{_copier_conf.answers_file}}.jinja`.
- `distrlab new <dir> --from answers.yml` calls `copier.run_copy` with a version tag. Allow a local template path for tests and offline work.

Check: generate a project, install it, run its smoke test. Test `copier update` between two local tags.

#### Step 3.2: components chosen by the user (P12)

- For an ordered list of names, create a class file, a config file and the chain in `model.py` (design R10). Placeholder shapes must match.
- First find out if Copier can create one file for each list item. If not, create these files after `run_copy`. Then `copier update` does not change them, which is acceptable.
- Reject names that are not valid Python or that clash (`model`, `torch`, `datasets`).

Check: projects with 1, 3 and 5 components train; wrong names are rejected.

#### Step 3.3: example data shapes

- Synthetic data and matching placeholders for `vector`, `sequence` and `image`.

Check: each variant generates and trains.

#### Step 3.4: interactive questions

- Implement the questions in design R12. Each has a default. For a new cluster, reuse the flow of steps 2.2a and 2.2b. Copier does not manage cluster files.

Check: test with scripted answers.
Owner check: create one project by hand.

#### Step 3.5: CI for generated projects

- CI creates each variant (data shape, strategy, scheduler) and runs its smoke test.

Check: CI passes.

#### Step 3.6: documentation and release 0.2

- Quickstart, cluster guide, "how to add a component". Prepare the release. **Stop before you publish.**

Owner check: a person who is not the owner meets the success measure (C1).

### Gate G3

### Phase 4: large models

#### Step 4.1: FSDP strategy

- FSDP2: `fully_shard` on each item of `fsdp_units()`, then on the root. Do not use FSDP1. Build the optimizer after sharding.

Check: CPU test with 2 processes; resume the checkpoint with 3 processes.

#### Step 4.2: mixed precision, accumulation, clipping

- `fp32`, `bf16`, `fp16` (with gradient scaler), gradient accumulation (`no_sync` for DDP), gradient clipping.

Check: accumulation gives the same result as the large batch within a stated tolerance. GPU precision modes are `NOT VERIFIED` on CPU.

#### Step 4.3: walltime guard and resubmission

- The engine gets the walltime minus a margin. Rank 0 decides to stop and sends the flag to all ranks. Then all save and exit. Without this agreement the job can hang.
- Optional resubmission, with a maximum count.

Check: local test with a very short limit.
Owner check (cluster): a job with a short walltime saves, stops and continues.

#### Step 4.4: export

- `distrlab export <run_id>` writes one `model.pt` for inference.

Check: the exported weights load into the plain model and give the same output.

### Gate G4

Owner check (cluster): a multi-node GPU run with `ddp` and with `fsdp`; resume with a different GPU count.

### Phase 5: comfort functions

The owner selects one at a time. Before you start, write its checks and wait for approval.

| Step | Function |
|---|---|
| 5.1 | `distrlab doctor`: check environment, scheduler, GPUs, shared paths |
| 5.2 | `distrlab add component`, `add experiment` (create files, print the lines for `model.py`, do not rewrite it) |
| 5.3 | `distrlab update` (Copier merge) |
| 5.4 | `distrlab eject trainer` |
| 5.5 | Loggers: TensorBoard, W&B, MLflow |
| 5.6 | Sweeps with job arrays |
| 5.7 | Slurm heterogeneous jobs |
| 5.8 | Apptainer containers |

### Phase 6: JAX

Do not start without a request from the owner. Same CLI, cluster files and schedulers; new
template, engine (sharding) and checkpoints (Orbax). `jax.distributed.initialize`
auto-detects Slurm and Open MPI; for PBS the launcher must pass the address, process count
and process id.

---

## 5. Design reference (final state, do not build ahead of the steps)

### R1. One package, two roles

```text
PyPI package "distrlab"
 ├── CLI      -> creates and manages projects   (no torch needed)
 └── runtime  -> used by the generated project  (extra: distrlab[torch])
```

- Installation with uv and pip is the delivery method.
- No install needed: `uvx distrlab new my-project`. Also support `pipx run` and `pip install`.
- A generated project depends on `distrlab[torch]~=0.x`, so repairs arrive as upgrades.

### R2. Library code and project code

| In the library | In the project (the user owns it) |
|---|---|
| Schedulers, script generation | Model components and `model.py` |
| Node launcher, distributed setup | `task.py` |
| Training loop, checkpoints, metrics | Data, loss |
| Config schema and validation | Config values, cluster files |

If a user needs a different loop, `distrlab eject trainer` copies it into the project.

### R3. Config before code

> If an answer only changes a value, write it to a config file.
> Generate different code only if the code must be different.

| Changes code | Changes config only |
|---|---|
| Project name, framework, component names, example data shape | Scheduler, queue, walltime, nodes, GPUs, strategy, precision, logger |

A change from DDP to FSDP is one line. A move from PBS to Slurm is a new cluster file.

### R4. Template engine: Copier

Copier has questions with choices, conditions and validation, records the answers in
`.copier-answers.yml`, and can merge later template changes with `copier update`. Updates
need a template in a git repository with version tags. So keep the template in this
repository and tag releases.

### R5. Queues and resources: cluster files and profiles

No commented lines and no static batch file for each queue. The cluster is data. The batch
script is generated at submission.

`distrlab cluster add` (steps 2.2a, 2.2b) writes this file from the user's answers and detected values.
Every name and number below is only an example of one user's answers (D5).

```yaml
# clusters/mycluster.yaml  (example values)
scheduler: pbs                  # pbs | slurm | local
account: null
gpu_resource: null              # only if the site does not use the usual GPU resource name
setup:                          # runs on each node before training
  - module load cuda12.9/toolkit/12.9
  - source .venv/bin/activate
default_profile: debug
profiles:
  debug:
    queue: gpu_debug
    walltime: "00:30:00"
    nodes: [{count: 1, gpus: 1, cpus: 8}]
  train:
    queue: gpu
    walltime: "04:00:00"
    nodes: [{count: 2, gpus: 8, cpus: 16}]
  mixed:
    queue: gpu
    walltime: "12:00:00"
    nodes:
      - {count: 1, gpus: 8, cpus: 64}
      - {count: 1, gpus: 4, cpus: 32}
extra_directives: []            # raw #PBS / #SBATCH lines
```

```bash
distrlab submit -p train experiment=baseline
distrlab submit -p train --nodes 4 --walltime 08:00:00 trainer.max_epochs=50
distrlab submit -p mixed --dry-run
```

Escape routes for unusual sites: `extra_directives` and `clusters/<name>.job.sh.j2`.

| Cluster file | PBS | Slurm |
|---|---|---|
| `queue` | `-q` | `--partition` |
| `account` | `-A` | `--account` |
| `walltime` | `-l walltime=` | `--time` |
| `nodes` | `-l select=...`, `place=scatter` | `--nodes`, `--gpus-per-node`, `--cpus-per-task` |
| one launcher for each node | `pbsdsh` | `srun --ntasks-per-node=1` |

A scheduler adapter has four functions: `render(job)`, `submit(script)`, `node_info()`,
`detect_queues()`.

### R6. Submission and launch

```text
distrlab submit
  1. compose and validate the config
  2. create runs/<experiment>/<run_id>/
  3. write config.yaml (frozen), git commit + diff, job.sh
  4. qsub / sbatch, save the job id
job.sh
  5. start "python -m distrlab.launch.node" once on each node
  6. wait, read each node's exit file, fail if one failed
node launcher
  7. count local GPUs, get node rank and head address
  8. derive the port from the job id
  9. start torchrun
```

The node launcher is Python, not a long quoted shell string. Optional: copy the code into the run directory, so that later edits do not change a queued job.

### R7. Training engine

```python
class Task:
    def build_model(self, cfg): ...
    def training_step(self, model, batch):   # return the loss
        x, y = batch
        return self.loss_fn(model(x), y)     # call model(...), so DDP can work
    def validation_step(self, model, batch): # return a dict of metrics
        ...
```

| Strategy | Use | Implementation |
|---|---|---|
| `single` | Debugging, one device | No wrapper |
| `ddp` | The model fits on one GPU | `DistributedDataParallel` |
| `fsdp` | The model does not fit | FSDP2 `fully_shard` (FSDP1 is deprecated) |

### R8. Nodes with different GPU counts

- On CPU, two `torchrun` agents with 1 and 2 processes formed one group of 3. This was not a GPU or multi-machine test.
- PBS: `select=1:ncpus=64:ngpus=8:mpiprocs=1+1:ncpus=32:ngpus=4:mpiprocs=1`.
- Slurm: needs a heterogeneous job (step 5.7).
- Warn the user: synchronous training runs at the speed of the slowest GPU. With FSDP, shards are even, so the smallest GPU memory is the limit.

### R9. Checkpoints

DCP for all strategies. In a CPU test with FSDP2, a checkpoint saved with 2 processes
loaded with 3 and gave the same output. Atomic write, `latest` pointer, no silent restart.

### R10. Model abstraction

The user gives component names in order. Each gets a class file and a config file.

```python
# src/<project>/model.py  (generated once, then the user owns it)
class Model(nn.Module):
    def __init__(self, backbone, manifold, head):
        super().__init__()
        self.backbone, self.manifold, self.head = backbone, manifold, head

    def forward(self, x):
        x = self.backbone(x)
        x = self.manifold(x)
        return self.head(x)
```

```python
# src/<project>/components/backbone.py
class Backbone(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Linear(in_dim, out_dim)   # placeholder: replace it

    def forward(self, x):
        return self.net(x)

    def fsdp_units(self):
        """Submodules that FSDP shards one by one, e.g. transformer blocks."""
        return [self]
```

For skip connections, branches or several heads, the user edits `forward`. No graph
language in version 1.

### R11. Environment

- Default: uv with a committed lock file. Options: pip + venv, conda. Containers later.
- Ask for the CUDA version and write the matching PyTorch index into `pyproject.toml`. pip users get the `--index-url` command in the README.
- Create the environment on the login node, on a shared file system. The job script never installs packages.

### R12. User experience

| Question | Asked when | Result |
|---|---|---|
| Project name | always | code |
| Framework | when there is more than one | code |
| Components, in order | always | code |
| Example data: vector, sequence, image | always | code |
| Where do you train: local, PBS, Slurm | always | config |
| Saved cluster, or a new one | cluster | config |
| Queue (detected or typed) | each profile | config |
| Profile name; nodes, GPUs, CPUs, walltime | each profile (as many as the user wants) | config |
| Setup commands | new cluster | config |
| Device and CUDA version | always | config + `pyproject.toml` |
| Default strategy | always | config |
| Precision, logger | optional | config |

```text
$ uvx distrlab new vision-lab
? Model components, in order     backbone, manifold, head
? Example data                   sequence
? Where will you train?          PBS
? Cluster                        new: mycluster
  found queues: gpu, gpu_debug, cpu
? Queues to use                  gpu, gpu_debug
? gpu: nodes x GPUs, walltime    2 x 8, 04:00:00
? gpu_debug: ...                 1 x 1, 00:30:00
? Setup commands                 module load cuda12.9/toolkit/12.9
? Device, CUDA version           GPU, 12.9
? Default strategy               DDP

Created. Next:
  cd vision-lab && uv sync
  uv run distrlab run                     # test on this machine
  uv run distrlab submit -p gpu_debug     # first cluster job
```

Commands (with the step that adds each one): `run` (1.5), `cluster add` (2.2a), `cluster detect` (2.2b), `submit --dry-run` (2.3), `submit`
(2.5), `resume` (2.6), `new` (3.1), `export` (4.4),
`doctor` (5.1), `add` (5.2), `update` (5.3), `eject` (5.4).

### R13. Layouts

```text
vision-lab/  (generated)               distrlab/  (this repository, final)
├── pyproject.toml                     ├── pyproject.toml
├── .copier-answers.yml                ├── copier.yml
├── clusters/mycluster.yaml            ├── template/
├── configs/                           ├── src/distrlab/
│   ├── config.yaml                    │   ├── cli/
│   ├── experiment/baseline.yaml       │   ├── cluster/
│   ├── model/<component>/             │   ├── schedulers/
│   ├── data/, optimizer/, trainer/    │   ├── launch/
├── src/vision_lab/                    │   ├── engine/
│   ├── components/                    │   └── backends/torch/
│   ├── model.py, task.py              ├── examples/
│   └── data.py, loss.py               └── tests/
├── tests/test_smoke.py
└── runs/   (not in git)
```

---

## 6. Test levels

| Level | Content | When |
|---|---|---|
| Unit | Schema, profiles, overrides, names | each commit |
| Reference scripts | Generated PBS and Slurm scripts | each commit |
| Generated projects | Create, then smoke test | each commit |
| Distributed (CPU) | `ddp`, `fsdp`, resume, reshard, uneven process counts | each commit |
| Scheduler (containers) | Submit, success, failure | each merge |
| Real cluster | NCCL, modules, shared disk, multi-node GPU | before each release |

## 7. Risks

| Risk | Action |
|---|---|
| Too many combinations for one maintainer | Config before code; PyTorch only; two schedulers |
| Each cluster is different | Setup commands, extra directives, custom template, `doctor` |
| No Slurm cluster for tests | Containers, reference scripts, an external tester |
| New torch or Hydra versions break projects | Version limits, lock files, weekly CI with new releases |
| Template updates conflict with user edits | Little generated code; logic stays in the library |
| Few users | Ask 3 to 5 colleagues to try it before Phase 3 |

## 8. Background

| Existing tool | What it does | Gap that distrlab fills |
|---|---|---|
| Hugging Face Accelerate | `accelerate config` questions, `accelerate launch`, multi-node, FSDP | No project or model layout |
| PyTorch Lightning / Fabric | Loop, DDP/FSDP, detects several clusters | Documented cluster list has no PBS entry; no project creator |
| PSI/J | Portable job submission, including Slurm and PBS | Submission only |
| NeMo-Run | Job management; documented backends: Slurm, Kubernetes, Docker, local | PBS is not named |
| Copier / Cookiecutter | Project generation | No ML runtime |

A short search found no tool that does the full flow for PBS and Slurm. This is not proof
that none exists.

Why TensorFlow is not recommended (D3): in the TensorFlow 2.21 announcement (March 2026),
Google listed security and bug fixes, dependency updates and community contributions as
its commitments, and recommended Keras 3, JAX and PyTorch for new generative AI work.
It would also add a third engine to maintain. If users ask for it, look at Keras 3 first;
its distribution API was documented for the JAX backend only.

## 9. Sources

- Copier configuration: https://copier.readthedocs.io/en/stable/configuring/
- Copier API: https://copier.readthedocs.io/en/stable/reference/api/
- Accelerate launch: https://huggingface.co/docs/accelerate/basic_tutorials/launch
- Lightning cluster environments: https://pytorch-lightning.readthedocs.io/en/stable/fabric/api/environments.html
- PSI/J user guide: https://psi-j-python.readthedocs.io/en/stable/user_guide.html
- NeMo-Run guide: https://docs.nvidia.com/nemo/automodel/latest/launcher/nemo-run.html
- FSDP2 tutorial: https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html
- JAX distributed init: https://docs.jax.dev/en/latest/_autosummary/jax.distributed.initialize.html
- Keras 3: https://keras.io/keras_3/
- TensorFlow 2.21: https://developers.googleblog.com/en/whats-new-in-tensorflow-221/
- uv with PyTorch: https://docs.astral.sh/uv/guides/integration/pytorch/
- Hydra 1.4 breaking changes: https://hydra.cc/docs/upgrades/1.3_to_1.4/breaking_changes/
- Test containers: https://hub.docker.com/r/kwwette/testing-batch-system/tags

## 10. Log (the agent adds entries; the owner decides)

| Date | Step | Finding or question | Owner answer |
|---|---|---|---|
| 2026-12-05 | 0.1 | The template crashes when a node runs more processes than it has GPUs. On a 1-GPU machine, `--nproc_per_node=2` fails with `CUDA error: invalid device ordinal`: each process uses its local rank as the GPU index, so rank 1 asks for `cuda:1`. The smoke test sets `CUDA_VISIBLE_DEVICES=""` to run on CPU. Not repaired. | |
| 2026-12-05 | 0.1 | P2 is partly fixed on `feat/framework`: commit `5cbd073` replaced the bare `except:` so that only a missing snapshot file means "not found". Step 0.4 must check what is still missing: whether a truncated `snapshot.pt` now stops the run, the metrics-file rule, and atomic save (P8). | Work continues on `feat/framework`, not `master`. |
| 2026-12-05 | 0.1 | The plan says "main", but the repository's main branch is `master`. | Tag `template-v0.1` goes on `master` `2198b25`. |
| 2026-12-05 | 0.1 | The owner commits each step. The agent leaves changes uncommitted, with no Claude attribution. This replaces "Commit there" in rule 9. | Decided by the owner. |
| 2026-12-06 | 0.3 | `pbsdsh -n <i>` picks line `<i>` of `PBS_NODEFILE`, but the script counts unique hosts (`sort -u`). The two only match while each `select` chunk has `mpiprocs=1`. With `mpiprocs=8`, the file has 8 lines per host, so `-n 1` is still the first host: both node launchers would start on one host. Not repaired; it affects step 0.7 and step 2.3. | |
| 2026-12-16 | 0.3 | The owner submitted the cluster check jobs, but after several weeks they have not started. The owner check is still open; the step stays `REVIEW`. | Move on to 0.4. |
| 2026-12-16 | 0.4 | `metrics.csv` and `metrics.png` are still written directly to the final file (`_save_metrics`). A job killed during that write leaves a partial CSV. Since 0.4, the next run then stops with "Cannot read metrics history" instead of resuming. The step only asked for atomic snapshots. Not repaired. | |
| 2026-12-16 | 0.5 | The step does not list `.github/workflows/ci.yml`, but CI installs only the dependencies (`uv pip install -r pyproject.toml`), so it could not import `example_project`. Added one line: `uv pip install --no-deps -e .`. | |
| 2026-12-16 | 0.6 | Checked on 1 GPU (RTX A3000, driver 580, NCCL), 1 process: train 2 epochs, then resume to 3, with torch 2.13.0+cu130 (locked) and torch 2.7.1+cu128. Both ran on `cuda:0`, resumed at epoch 2, and wrote epochs 1,2,3. Multi-GPU and multi-node are still not verified. | |
| 2026-12-20 | 0.7 | On a Mac, training does not start: PyTorch selects `mps` also with `CUDA_VISIBLE_DEVICES=""`, and `mps` has no distributed backend (`No backend type associated with device type mps`). So `test_smoke.py` and `test_snapshots.py` fail there. Not repaired. | |
| 2026-12-20 | 0.7 | On the same Mac, `torchrun --standalone` resolved the loopback address to an `ip6.arpa` name and timed out after 300 s. This is a property of the machine or network. Not repaired. | |
| 2026-12-20 | 0.7 | The GPU count of a node comes from `nvidia-smi -L`, which ignores `CUDA_VISIBLE_DEVICES`. If PBS limits a job to some GPUs of a node only through that variable, the count is too high. Also, a job that mixes GPU nodes and CPU-only nodes would use two different backends; not tested, probably fails. | |
| 2026-12-22 | 0.7 | On the cluster, PBS does not set `CUDA_VISIBLE_DEVICES` and `nvidia-smi` shows all 4 GPUs of a node, so a job that requests fewer uses all 4. Request whole nodes (`ngpus=4`). The default in the job script is now 4. | |
| 2026-12-22 | 1.1 | The template is now `examples/basic/`, with its own lock file and an editable path to `distrlab` (not a uv workspace, so `.venv` stays next to the job script). Existing clones, also on the cluster, must run `uv sync` in that folder and submit jobs from it. Tests run with `uv run --project examples/basic pytest -q`. | |
| 2026-12-23 | 1.3 | `validation_step` returns a dict, but the engine uses only its `loss`: other metrics are ignored, because `metrics.csv` has fixed columns. With `seed` set, every rank seeds the same way, so ranks draw the same dropout masks. Not repaired. | |
| 2026-12-23 | 1.4 | Owner: old `snapshot.pt` files need not stay loadable. Checkpoints are local paths only, for load and save (P9). With another number of processes, the random state is not restored. | |
| 2026-12-24 | 1.5 | `distrlab run` reads the module to start from `[tool.distrlab] module` in the project's `pyproject.toml` (the design does not say how). With 1 process it sets `trainer_config.strategy=single` unless an override asks for `ddp`, also if the config file says `ddp`. | |
| 2026-12-24 | 1.6 | The example finds `config/` through a path relative to `main.py`, so it works only from an editable install (`uv sync`). A regular `pip install` of the example fails with "Primary config directory not found". Not repaired; it matters for generated projects (step 3.1). | |
| 2026-12-24 | 1.6 | A new install of `distrlab[torch]` takes the newest PyTorch (2.16.0 today, no upper limit). All tests pass with it on CPU. | |
| 2026-12-28 | G1 | Owner accepts Phase 1. Publishing to PyPI is postponed (agent suggested after step 3.1). `pbs_info.txt` is in the repository folder, not committed. Owner ran a training job and a resume job on the cluster; all nodes exited with 0 and the second printed `Resuming training from checkpoint at epoch 3`. | |
| 2026-12-28 | plan | Owner: nothing about a particular cluster may be built in (D5). The cluster questions and detection move from 3.5 to the new step 2.2; the old steps 2.2 to 2.8 are now 2.3 to 2.9, and 3.6 and 3.7 are now 3.5 and 3.6. Older entries in this log use the numbers of their date. No cluster file is written by hand. | |
| 2026-12-28 | plan | Owner: cluster values can be typed by hand or detected; detection must also work through a script run on the cluster. Step 2.2 is split into 2.2a (manual) and 2.2b (detection). | |
| 2026-12-28 | plan | Owner approved a new step 2.10 for the project's own metrics, before Phase 3 (see the 1.3 entry: extra values of `validation_step` are ignored). | |
| 2026-12-28 | 2.2a | Owner: the questions must be short and clear. `cluster add` does not ask for `gpu_resource`; it stays a key of the file, and step 2.2b detects it. | |
| 2026-12-28 | plan | Owner: added to step 2.3 how the cluster file is chosen (`--cluster` when there is more than one). | |
| 2026-12-28 | plan | Owner: questions may differ by scheduler. The examples in `cluster add` now fit the chosen scheduler; the rest of the Slurm differences are listed in step 2.8. | |
