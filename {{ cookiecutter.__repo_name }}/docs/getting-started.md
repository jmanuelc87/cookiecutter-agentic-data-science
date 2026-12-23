# Getting started

You need [uv](https://docs.astral.sh/uv/), Git and Make on macOS with Apple Silicon or on
Linux x86_64.

```bash
make setup
make check
make pipeline
```

`make setup` installs the locked dependencies. `make check` runs the linter, the type checker
and the tests. `make pipeline` trains and evaluates a model. A new project does this with a small
synthetic dataset, so it needs no accounts, servers or real data.

{% if cookiecutter.framework == "pytorch" %}
On a machine with an NVIDIA GPU, run `make setup-gpu` instead of `make setup`, then
`make gpu-check`. Run every other command through Make, because a plain `uv sync` or `uv run`
replaces the GPU build of PyTorch with the CPU build.

{% endif %}
Facts about the project, such as the metric and the split strategy, are in `project_brief.yaml`. Training
settings are in `configs/training.yaml`. Run `make` to list all commands.

## Tracking

{% if cookiecutter.tracking == "mlflow" %}
Runs are stored in `.tracking/` on this machine. Browse them with:

```bash
uv run --no-sync mlflow ui --backend-store-uri sqlite:///.tracking/mlflow.db
```

Set `MLFLOW_TRACKING_URI` in `.env` to use a server.
{% else %}
W&B runs offline and stores runs in `.tracking/` on this machine. To share them, first set
`external_services.run_data_allowed` to `true` in `project_brief.yaml`, then:

```bash
uv run --no-sync wandb login
uv run --no-sync wandb sync .tracking/wandb/offline-run-*
```

Set `WANDB_MODE=online` in `.env` to upload new runs directly.
{% endif %}

## This site

`make docs` builds the site into `site/`, and `make docs-serve` previews it. Nothing publishes it.
If you publish it yourself, check who can read it: a published site may be public even if the
repository is private.
