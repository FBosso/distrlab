# distrlab

**Distributed Training Lab (DisTrLab)** runs the same PyTorch training on your machine and
on an HPC cluster. The `distrlab` package holds the training loop: distributed setup,
checkpoints, resume and metrics. Your project holds the model, the data and the loss, with
[Hydra](https://hydra.cc) config files.

This is an early release. It comes with an example project (encoder -> latent -> decoder on
synthetic data) that you copy and change. A command that creates new projects is planned.

## Install

```bash
pip install "distrlab[torch]"   # or: uv add "distrlab[torch]"
```

The package without the extra has only the `distrlab` command and does not install PyTorch.

## Quickstart

The example is the project in [`examples/basic/`](https://github.com/FBosso/distrlab/tree/master/examples/basic)
of the repository. Clone it, and run the commands below from that folder.

```bash
git clone https://github.com/FBosso/distrlab.git
cd distrlab/examples/basic
uv sync
uv run distrlab run
```

Trains the example model for a few epochs on synthetic data, writing checkpoints, a
resumable `metrics.csv`/`metrics.png`, and logs under `outputs/example/<timestamp>/`.

## Structure

The repository holds the `distrlab` package (`src/distrlab/`: distributed setup and the training loop; torch comes with the
extra `distrlab[torch]`), its tests (`tests/`) and the template (`examples/basic/`), which
depends on the package through an editable path. Run the tests from the repository root with
`uv run --project examples/basic pytest -q`.

Inside `examples/basic/`:

- `config/`: Hydra config tree. `config.yaml` sets defaults + trainer params.
  `config/experiment/*.yaml` selects a full experiment (which model components, dataset,
  loss, optimizer); `config/component/*/` holds the swappable pieces each experiment
  picks from. See `config/experiment/example.yaml` for the pattern.
- `src/`: the job script, and the code in the package `src/example_project/`. See
  `examples/basic/src/README.md`. Start the code as a module (`-m example_project.main`), not as a file.

## Running it

**Locally:**
```bash
uv run distrlab run [hydra overrides...]         # 1 process, no process group
uv run distrlab run -n <N> [hydra overrides...]  # N processes with DDP, through torchrun
```
`distrlab run` starts the module that `[tool.distrlab]` in `pyproject.toml` names. With 1
process it uses `trainer_config.strategy=single`, which also works on a Mac GPU (`mps`).
`torchrun ... -m example_project.main` still works and uses the strategy of the config.

**On an HPC cluster (PBS):**
```bash
qsub -v experiment=<name>,hydra_overrides="trainer_config.max_epochs=25" src/train_multi_node.sh
```
Edit the lines marked `EDIT ME` (queue, resources, module names) for your cluster first.

Each node starts one process for each of its GPUs, or one CPU process if it has none. The
rendezvous port comes from the job number (20000 to 39999); set another one with
`-v master_port=<port>`.

`hydra_overrides` is split into words with shell quoting rules, and nothing in it is
expanded. `qsub -v` splits its list at commas, so an override with a comma (for example a
list, `[1,2]`) cannot be passed this way: put it in an experiment config.


## Checkpoints and resume

Each run keeps its checkpoints in `<run dir>/checkpoints/`: `latest` names the one to resume
from (saved every `save_every` epochs), `best` the one with the lowest validation loss. The
last `keep_last` checkpoints and the best one are kept. To resume, start again with
`hydra.run.dir=<run dir>` (on the cluster, `-v run_dir=<run dir>`); the number of processes
may differ. The run directory must be a local path that all nodes share.

Runs saved by earlier versions as `snapshot.pt` cannot be resumed with this version.

## Adapting this to your own project

1. Write your `Dataset` under `src/example_project/datasets/` (see `mock.py` for the expected item
   shape) and a matching `config/component/dataset/*.yaml`. Its `_target_` is the full
   import path, for example `example_project.datasets.mock.MockDataset`.
2. Replace `src/example_project/models/component_1/2/3` with your own architecture (that can have an 
   arbitrary number and type of components) `model.py`'s forward pass is a fixed 
   `component_1 -> component_2 -> component_3` pipeline. Add more stages there if three 
   doesn't fit.
3. Make a new `config/experiment/*.yaml` referencing your components, and make it the default
   in `config/config.yaml`.
4. Point `task.py` at your model. Override its other methods only if your training step, data
   or loss differ from the defaults. Everything else (the loop, `main.py`, the launch scripts) should keep working
   unmodified.

## Citation

If this template is useful in your work, please cite it:

```bibtex
@software{distrlab,
  author = {FBosso},
  title = {distrlab: the same PyTorch training locally and on an HPC cluster},
  url = {https://github.com/FBosso/distrlab},
  year = {2026}
}
```

See [`CITATION.cff`](https://github.com/FBosso/distrlab/blob/master/CITATION.cff) for the machine-readable version.

## License

MIT — see [`LICENSE`](https://github.com/FBosso/distrlab/blob/master/LICENSE).
