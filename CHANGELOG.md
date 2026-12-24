---
noteId: "6a664d40ff7211f19689e3f3f245057a"
tags: []

---

# Changelog

## 0.1.0

First release of the `distrlab` package.

- `distrlab[torch]`: a training loop for PyTorch, with `ddp` and `single` strategies,
  distributed checkpoints, resume with another number of processes, and `metrics.csv` and
  `metrics.png`.
- A `Task` interface: a project defines its model, and can override the data, the loss and
  the training and validation steps.
- `distrlab run [-n N] [overrides]` trains on this machine.

Not in this release: a command that creates a new project, and job submission from
`distrlab`. The example project in the repository has a PBS job script.

Checkpoints replace the `snapshot.pt` files of the template (tag `template-v0.1`), which
this version does not read.
