# {{ cookiecutter.project_name }}

{{ cookiecutter.description }}

## Start

You need [uv](https://docs.astral.sh/uv/), Git and Make, on macOS with Apple Silicon or Linux x86_64.

```bash
make setup      # install the dependencies
make check      # lint, type check and test
make pipeline   # {{ "check the pairs, split them, train and evaluate" if cookiecutter.task == "r2r" else "validate data, build features, train and evaluate" }}
```

A new project runs on a small synthetic dataset, so this needs no accounts, servers or real data. The
results are in `reports/run.json` and `reports/figures/`. Run `make` to list all commands.

Commit `uv.lock` after the first setup, so everyone uses the same versions.

## Make it yours

Fill in `project_brief.yaml`, then work through `CUSTOMIZE.md`. Agents follow `AGENTS.md`.

## Structure

```text
configs/          training settings; evaluation settings (protected)
data/             raw, external, interim{{ ", processed and generated" if cookiecutter.task == "r2r" else " and processed" }} data; not in Git
{% if cookiecutter.docs == "mkdocs" %}
docs/             documentation site
{% endif %}
models/           trained model; not in Git
notebooks/        exploration, named like 1.0-abc-initial-exploration.ipynb
references/       data dictionary
reports/          results, figures and model card
tests/            tests, all with synthetic data
{{ cookiecutter.__module_name }}/  source code
```

The layout and conventions follow
[Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/): the pipeline can be
repeated from raw data, raw data never changes, and shared notebook code moves into the package.

{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/docs/readme.md" %}
{% elif cookiecutter.data_type != "tabular" %}
{% include "data/media/docs/readme.md" %}
{% endif %}
## How results stay honest

{% include "tasks/r2r/docs/rules.md" if cookiecutter.task == "r2r" else "tasks/" ~ cookiecutter.task ~ "/rules.md" if cookiecutter.data_type == "tabular" else "data/media/docs/rules.md" %}

## Tracking

{% if cookiecutter.tracking == "mlflow" %}
MLflow stores runs and models in `.tracking/`. Browse them with:

```bash
uv run --no-sync mlflow ui --backend-store-uri sqlite:///.tracking/mlflow.db
```

To use a server, set `MLFLOW_TRACKING_URI` in `.env`. The code refuses a server on another machine
unless `external_services.run_data_allowed` is `true` in `project_brief.yaml`.
{% else %}
W&B runs offline and stores runs and models in `.tracking/`, so no account is needed. To share runs:

1. Set `external_services.run_data_allowed` to `true` in `project_brief.yaml`.
2. Run `uv run --no-sync wandb login`. The key is stored outside the project; never put it in a
   committed file.
3. Upload earlier runs with `uv run --no-sync wandb sync .tracking/wandb/offline-run-*`.
4. Set `WANDB_MODE=online` in `.env` to upload new runs directly.

Raw data, data rows{% if cookiecutter.task == "r2r" %}, inputs, outputs{% elif cookiecutter.data_type != "tabular" %}, samples{% endif %} and source code are not uploaded. The model, its metadata, metrics and figures
are.
{% endif %}

Training registers its model as `candidate`. After an evaluation, a person can run `make promote` to
make it the `champion`.{% if cookiecutter.tracking == "wandb" %} This links the model to the W&B registry, which needs online mode.{% endif %}

{% if cookiecutter.data_versioning == "dvc" %}
## DVC

`dvc.yaml` defines the pipeline. DVC versions data and models, and {% if cookiecutter.tracking == "mlflow" %}MLflow{% else %}W&B{% endif %} keeps the history of
experiments. Commit `dvc.yaml`, `dvc.lock` and `*.dvc` files to Git.

{% if cookiecutter.task == "r2r" %}
- **Add raw data:** `uv run --no-sync dvc add data/raw/manifest.csv{% if cookiecutter.input_resource != "text" %} data/raw/inputs{% endif %}{% if cookiecutter.output_resource != "text" %} data/raw/outputs{% endif %}`. Each one is tracked
  separately. Do not add all of `data/raw`, because Git tracks a file in it.
{% elif cookiecutter.data_type == "tabular" %}
- **Add raw data:** `uv run --no-sync dvc add data/raw/<file>`
{% else %}
- **Add raw data:** `uv run --no-sync dvc add data/raw/manifest.csv data/raw/files`. Do not add all of
  `data/raw`, because Git tracks a file in it. A file that is added, changed or removed marks the pipeline
  as changed.
{% endif %}
- **Repeat unchanged steps:** `make pipeline FORCE=1`. DVC normally skips them, and then no new
  tracking run is created.
- **Add a remote**, for example on S3. Keep credentials in `.dvc/config.local`, which Git ignores:

  ```bash
  uv run --no-sync dvc remote add --default storage s3://<bucket>/<folder>
  uv run --no-sync dvc remote modify --local storage access_key_id <id>
  uv run --no-sync dvc remote modify --local storage secret_access_key <key>
  ```

  Remotes need an extra package, such as `dvc-s3` in the `dev` group. Check the data rules in
  `project_brief.yaml` before you push.

`make setup` runs `git init` if the project is not in a Git repository, because DVC needs one. It
never creates a commit.
{% else %}
## Pipeline

The Makefile skips steps whose inputs did not change, and then no new tracking run is created. Repeat
everything with `make -B pipeline`. `reports/run.json` stores a hash of the raw data.
{% endif %}
{% if cookiecutter.framework == "pytorch" %}

## PyTorch and GPUs

| Machine | Command | PyTorch build |
|---|---|---|
| macOS, Apple Silicon | `make setup` | PyPI, with MPS |
| Linux x86_64 | `make setup` | CPU |
| Lightning.ai Studio with a GPU | `make setup-gpu`, then `make gpu-check` | CUDA (`{{ cookiecutter._cuda_index }}`) |

One `uv.lock` covers all three. Windows and Intel Macs are not supported.

- Run commands through Make. They use `uv run --no-sync`; a plain `uv run` or `uv sync` replaces the
  GPU build with the CPU build.
- The device is chosen automatically: CUDA, then MPS, then CPU. Set `device` in
  `configs/training.yaml` to force one. A model trained on any device loads everywhere.
- All random generators are seeded, but results may differ slightly between devices.
- Copy data to a cloud GPU only if `external_services.cloud_gpu_allowed` is `true` in
  `project_brief.yaml`.

To change the PyTorch version, find a CUDA index that has it on
[pytorch.org](https://pytorch.org/get-started/locally/). Then, in one change to `pyproject.toml`:

1. Set the new version in both the `cpu` and `gpu` groups.{% if cookiecutter.data_type in ["image", "audio"] %} Upgrade {{ "`torchvision`" if cookiecutter.data_type == "image" else "`torchaudio`" }} in the same change, to the
   version that belongs to it.{% elif cookiecutter.task == "r2r" and cookiecutter.__r2r_pair != "T2T" %} Upgrade the other `torch` packages there in the same
   change, to the versions that belong to it.{% endif %}

2. Replace `{{ cookiecutter._cuda_index }}` in the index name, its URL and {{ "every entry of " if cookiecutter.data_type in ["image", "audio"] or cookiecutter.task == "r2r" }}`tool.uv.sources`.
3. Run `make setup` and `make check`, then `make setup-gpu` and `make gpu-check` on a GPU machine.
{% endif %}
{% if cookiecutter.docs == "mkdocs" %}

## Documentation

`make docs` builds the site into `site/` and fails on warnings and broken links. `make docs-serve`
previews it. Nothing publishes the site. If you publish it, check who can read it: a published site
may be public even if the repository is private.
{% endif %}
{% if cookiecutter.github_owner %}

## Protected files

`.github/CODEOWNERS` names {{ cookiecutter.github_owner }} as owner of the brief, the evaluation code
and settings, the guardrail tests, the CI workflow and `LICENSE`. GitHub enforces this only after you
turn on branch protection for `main` with **Require review from Code Owners**.
{% endif %}

## License

{{ cookiecutter.__copyright }}

{% if cookiecutter.license == "none" %}
No license is granted for this project. `Private :: Do Not Upload` in `pyproject.toml` stops an
accidental upload to PyPI.
{% else %}
This project is under the [{{ cookiecutter.__license_name }}](LICENSE).
{% endif %}
{% if cookiecutter.license == "Apache-2.0" %}

There is no `NOTICE` file. One is needed if the project includes Apache-licensed work that has its own
`NOTICE` file, because section 4(d) requires its attribution notices to be kept. It can also hold
attribution notices of this project.
{% endif %}

This covers only the project itself. It does not replace the terms of dependencies, datasets or
pretrained models. `references/data-dictionary.md` lists the terms of each dataset.
