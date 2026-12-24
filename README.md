# distrlab

**Distributed Training Lab (DisTrLab)** is an open-source, Hydra-based experimentation
template. Pull it and get straight to your experiments, with a clear path to scaling them
across hundreds of GPUs without wiring anything yourself.

You write the code for your architecture, drop it in the right place, and pair it with a
config file per component. That's it, you're ready to scale. Want to swap a backbone for
a benchmark, or go from "an idea on my laptop" to a DDP run on an HPC cluster? Thanks to
Hydra, that's just a config change: one training loop (`distrlab.engine`),
one config tree, and the same `example_project.main` drive every launch path, local or PBS/torchrun on HPC. 
Interrupted runs resume automatically too: model, optimizer, and scheduler state are 
checkpointed regularly by design.

Ships with a minimal, synthetic-data example (encoder -> latent -> decoder, trained on a
generated sine-mixture series) so the whole stack runs with zero setup. Swap it for your
own model and data. The plumbing around it doesn't change.

## Quickstart

The template is the project in `examples/basic/`. Run all the commands below from that folder.

```bash
cd examples/basic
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
  title = {distrlab: a Hydra-based experimentation template for local and HPC training},
  url = {https://github.com/FBosso/distrlab},
  year = {2026}
}
```

See [`CITATION.cff`](./CITATION.cff) for the machine-readable version.

## License

MIT — see [`LICENSE`](./LICENSE).
