# {{ cookiecutter.project_name }}: instructions for agents

{{ cookiecutter.description }}

{{ {"forecasting": "Forecasting of time series", "anomaly_detection": "Tabular anomaly detection"}.get(cookiecutter.task, "Tabular " ~ cookiecutter.task) }} with {% if cookiecutter.framework == "pytorch" %}PyTorch{% else %}scikit-learn{% endif %}, {% if cookiecutter.tracking == "mlflow" %}MLflow{% else %}Weights & Biases (W&B){% endif %}{% if cookiecutter.data_versioning == "dvc" %}, DVC{% endif %}{% if cookiecutter.docs == "mkdocs" %}, MkDocs{% endif %} and uv.

## Workflow

1. Read `project_brief.yaml`. If `status` is `demo`, ask the user for the missing facts and write them
   there, then set `status: ready`. Never invent {{ {"forecasting": "the target, metric or horizon", "anomaly_detection": "the labels, metric or alert budget", "clustering": "the purpose, features or group limits"}.get(cookiecutter.task, "the target, metric or split strategy") }}.
2. Complete the tasks in `CUSTOMIZE.md`, one at a time.
3. Run `make check` after each task and `make pipeline` at the end.{% if cookiecutter.docs == "mkdocs" %} Then run `make docs`.{% endif %}

4. Report the results against the baseline from `reports/run.json`, with your assumptions and the
   limitations.
{% if cookiecutter.task == "anomaly_detection" %}
   Describe alerts as findings to review, not proven facts. Without labels, never report accuracy or say
   that an alert is right; give the user `data/processed/review.csv` to check.
{% elif cookiecutter.task == "clustering" %}
   Describe groups as findings to review, not proven facts. Report `evidence_of_groups` first.
{% endif %}

## Commands

| Command | Purpose |
|---|---|
| `make setup` | install the locked dependencies |
{% if cookiecutter.framework == "pytorch" %}
| `make setup-gpu` | install the CUDA build of PyTorch instead, on Lightning.ai |
| `make gpu-check` | show the GPU setup and run one training step on CUDA |
{% endif %}
| `make data`, `make features` | validate raw data; build features and split |
| `make train` | choose a model with {{ "backtesting" if cookiecutter.task == "forecasting" else "cross-validation" }} and train it |
| `make evaluate` | score the model and the baselines on the test set |
| `make pipeline` | everything from data to evaluate |
| `make predict` | {{ {"forecasting": "forecast the periods after the history", "clustering": "find the group of the rows"}.get(cookiecutter.task, "score the rows") }} in `data.scoring_path` |
| `make lint`, `make typecheck`, `make test` | single checks |
| `make check` | all three checks |
{% if cookiecutter.docs == "mkdocs" %}
| `make docs`, `make docs-serve` | strict build and local preview of the site |
{% endif %}
| `make promote` | **people only** |

{% if cookiecutter.data_versioning == "dvc" %}
`dvc.yaml` is the only definition of the pipeline. DVC skips unchanged steps, so they create no new
tracking run. Repeat them with `make pipeline FORCE=1`.
{% else %}
The Makefile defines the pipeline and skips steps whose inputs did not change, so they create no new
tracking run. Repeat them with `make -B pipeline`.
{% endif %}

To fix style, run `uv run --no-sync ruff check --fix .` and `uv run --no-sync ruff format .`.

## Structure

| Path | Content |
|---|---|
| `project_brief.yaml` | facts about the project; ask the user |
| `configs/training.yaml` | data paths, candidate models, seed |
| `configs/evaluation.yaml` | **protected** split and evaluation settings |
| `{{ cookiecutter.__module_name }}/dataset.py` | loading, `SCHEMA`, synthetic data |
| `{{ cookiecutter.__module_name }}/features.py` | features and preprocessing for train and predict |
| `{{ cookiecutter.__module_name }}/evaluation.py` | **protected** splits, leakage checks, metrics, baselines |
| `{{ cookiecutter.__module_name }}/modeling/` | model, training and prediction |
| `{{ cookiecutter.__module_name }}/plots.py` | figures and error analysis |
| `{{ cookiecutter.__module_name }}/tracking.py` | the only module that imports {% if cookiecutter.tracking == "mlflow" %}`mlflow`{% else %}`wandb`{% endif %} |
| `tests/test_guardrails.py` | **protected** leakage, test set and baseline tests |
| `reports/run.json` | complete record of the last evaluated run |
| `notebooks/` | exploration only, named like `1.0-abc-initial-exploration.ipynb` |

## Rules

- Do not change the split, metric{% if cookiecutter.task in ["classification", "anomaly_detection"] %}, threshold{% endif %} or guardrail tests without explicit user approval.
- Do not weaken or skip a test to make it pass.
- Do not edit `LICENSE`, change the project license or remove third-party notices without explicit user
  approval.
- Before you add a dependency, dataset or pretrained model, check its license and report terms that may
  conflict with the project's use.
- Follow the project license and the user's instructions about which tools may access the project.
- Do not read or print sensitive raw data. Use `SCHEMA`, the data dictionary and
  `make_synthetic_data`.
- Never edit `data/raw`. Never commit data, models or secrets.
- Choose models with {{ "backtesting" if cookiecutter.task == "forecasting" else "cross-validation" }} on training data. Only the evaluate step reads the test set.
{% if cookiecutter.task == "forecasting" %}
- Features use only what is known at the forecast origin. Put anything learned from several series in
  `build_preprocessor`, never in `build_features`.
{% else %}
- Put anything learned from several rows in `build_preprocessor`, never in `build_features`.
{% endif %}
{% if cookiecutter.task == "anomaly_detection" %}
- Labels only compare and evaluate models. Never use them as a feature or for fitting.
{% endif %}
- Move code that notebooks share into the package.
- When behavior changes, update docstrings, `references/data-dictionary.md` and
  `reports/model-card.md`. Do not type metrics into documentation; refer to the generated results.
  Never include real data rows.
- New dependencies go in `pyproject.toml`; then run `{% if cookiecutter.framework == "pytorch" %}make setup` (or `make setup-gpu` on a GPU machine){% else %}make setup`{% endif %}.
{% if cookiecutter.framework == "pytorch" %}
- Run commands through Make. A plain `uv run` or `uv sync` can replace the GPU build of PyTorch.
- Do not change the PyTorch version or the CUDA index separately; see `README.md`.
{% endif %}

Ask for explicit user approval before you:

- run `make promote`
{% if cookiecutter.task == "clustering" %}
- give names to the groups
{% endif %}
{% if cookiecutter.tracking == "wandb" %}
- turn on W&B online mode or run `wandb sync`
{% else %}
- set `MLFLOW_TRACKING_URI` to another machine
{% endif %}
{% if cookiecutter.data_versioning == "dvc" %}
- add or push to a DVC remote
{% endif %}
{% if cookiecutter.framework == "pytorch" %}
- start or stop a cloud GPU, or copy data to one
{% endif %}
{% if cookiecutter.docs == "mkdocs" %}
- publish the documentation
{% endif %}
