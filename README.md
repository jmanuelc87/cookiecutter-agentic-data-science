# Agent-friendly data science template

A [Cookiecutter](https://cookiecutter.readthedocs.io/) template for machine learning projects.
An AI agent, or a person, first chooses validated options, then writes the project-specific code in
clearly marked places.

A new project already works: it trains, evaluates and documents a small model on synthetic data,
without accounts, servers or real data.

| Choice | Options |
|---|---|
| Task | classification, regression, forecasting, anomaly detection, clustering |
| Framework | scikit-learn, PyTorch (not for clustering) |
| Experiment tracking | MLflow, Weights & Biases |
| Data versioning | DVC, or Make alone |
| Documentation site | MkDocs, or none |
| License | none, MIT, Apache 2.0, MIT + No Claude 1.0 |

## Tasks

| `task` | Use it to | Models | Compared with |
|---|---|---|---|
| `classification` | predict one of two or more categories for each row | logistic regression, trees or a network | class frequencies |
| `regression` | predict a number for each row | linear model, trees or a network | training median |
| `forecasting` | predict the next periods of one or many related series | gradient boosting or a network on past values | last value, seasonal naive |
| `anomaly_detection` | find unusual rows, with or without labels for evaluation | Isolation Forest or an autoencoder | robust z-score, random scores |
| `clustering` | discover groups of rows | k-means | the same model on shuffled data |

Each project has one task, and contains nothing of the others. Choose with care: it cannot be changed
later. "Choose a task" in `AGENTS.md` helps with unclear cases. Not supported: several targets or labels
per row, probabilistic or hierarchical forecasts, anomalies within sequences, and text or images.

Without labels, anomalies are findings for a person to review, and so are the groups of a clustering
project. Their results never claim to be proven.

## Generate a project

You need [uv](https://docs.astral.sh/uv/), Git and Make, on macOS with Apple Silicon or Linux x86_64.

```bash
uv run scripts/generate.py --answers examples/answers.json --output-dir ..
cd ../customer-churn
make setup
make check
make pipeline
```

`examples/` has one answers file for each task: `answers.json` (classification),
`answers-with-license.json` (regression, with a license), `forecasting.json`, `anomaly-detection.json` and
`clustering.json`. Copy one and change it for your own project. `AGENTS.md` explains each option. The
wrapper rejects unknown options, invalid values and template syntax, and never overwrites a folder. Add
`--dry-run` to check the answers without generating. The new project records its options in
`.template-answers.json`.

To answer questions interactively instead, run `uvx cookiecutter <path to this repository>`. This
skips the wrapper's checks and does not write `.template-answers.json`.

## Choose a license

| `license` | License | In `pyproject.toml` |
|---|---|---|
| `none` (default) | No license granted | classifier `Private :: Do Not Upload` |
| `MIT` | MIT License | `MIT` |
| `Apache-2.0` | Apache License 2.0 | `Apache-2.0` |
| `MITNC-1.0` | MIT + No Claude License 1.0 | `LicenseRef-MITNC-1.0` |

- `none` creates no `LICENSE` file, and gives others no permission to use, change or share the project.
- `MIT` permits use, changes and sharing. Copies keep the copyright and license notice.
- `Apache-2.0` permits the same and has an explicit patent license. Copies keep the license and notices,
  and state changes.
- `MITNC-1.0` gives MIT-style permissions to everyone except Anthropic, PBC and the related parties
  defined in its Section 2. Copies and derived work keep the copyright, license notice and Section 2. It
  is not a non-commercial license, and it is not OSI-approved.

`copyright_holder` defaults to `author_name`, and `copyright_year` to the current year. Every license
except `none` needs a real holder name. The project's `LICENSE`, `pyproject.toml`, README, model card
and site footer all show the choice.

The official texts are in `{{ cookiecutter.__repo_name }}/licenses/`. `sources.json` records where each
one came from, when, and its SHA-256 checksum. Generation needs no network access.

## Customize a project

1. Fill in `project_brief.yaml`: the facts that the task needs, the metric, the split strategy and what may leave the
   machine. Set `status: ready`; validation then fails while demo values remain.
2. Work through `CUSTOMIZE.md`. It lists every `AGENT:EXTEND` marker with its goal, files, constraints
   and the command that proves it is done.
3. Run `make check` after each task and `make pipeline` at the end.

Agents follow the project's own `AGENTS.md`. Guardrail tests check for leakage, test set use and
missing baselines.

## PyTorch and GPUs

One `uv.lock` covers macOS with MPS, Linux with the CPU build, and Linux with CUDA. On a Lightning.ai
Studio, run `make setup-gpu` and `make gpu-check` instead of `make setup`. Windows and Intel Macs are
not supported.

The PyTorch version and CUDA index are `_torch_version` and `_cuda_index` in `cookiecutter.json`.
Change them together, then run the tests: one checks that the lockfile resolves for every platform and
Python version.

## Develop the template

```bash
uv run pytest -n auto          # fast: generates and checks all 72 combinations, with rotating licenses
uv run pytest -m full -n 4     # full: installs 9 projects and runs their commands
```

One fast test needs network access, to resolve PyTorch. CI runs the fast tests on every change, and
the full tests on `main` and on demand.

### Add an option

1. Add the variable to `cookiecutter.json`, default first, with its text in `__prompts__`.
2. Add the same values and default to `answers.schema.json`, and to `examples/answers.json`.
3. Use the option in `{{ cookiecutter.__repo_name }}/` with `{% if %}` blocks. A tag alone on a line
   leaves no blank line. List files that only this option needs in `hooks/post_gen_project.py`.
4. In `tests/helpers.py`, add it to `OPTIONS` and choose its values in `full_combinations`. In
   `tests/test_generated.py`, add its files, and the words that must not appear without it.
5. Describe it in `AGENTS.md`, and in the project's `AGENTS.md`, `README.md` and docs.
6. Increase `_template_version`, and `version` in `pyproject.toml`. Run the fast and full tests.

To add a value to an existing option, follow the same steps.

### Add a task

`train.py`, `predict.py`, `tracking.py`, the Make commands and the pipeline steps are the same for every
task; a test compares them. The differences are in `templates/tasks/<task>/`, and code that several tasks
share is in `templates/common/`. The project files include these fragments, so generated code reads as if
it was written for one task.

1. Add the value as in "Add an option". The five tasks are the examples to copy from.
2. Create `templates/tasks/<task>/` with the files below. Every module offers the same functions:

   | File | Content |
   |---|---|
   | `dataset.py`, `synthetic.py`, `data_problems.py` | `SCHEMA`, `make_synthetic_data`, `validate_schema` |
   | `features.py` | `build_features`, `feature_columns`, `build_preprocessor` |
   | `evaluation.py` | `TASK`, `METRICS` with direction and explanation, `split_frame`, `fold_frames`, `finish_model`, `score_model`, `baseline_estimators` |
   | `model.py`, `candidates.yaml`, `network.py` | `candidate_models`, `build_estimator`, `fit_estimator`, `predict_rows` with the output columns |
   | `plots.py` | `make_figures`, `error_analysis` |
   | `brief.yaml`, `brief_types.py`, `brief_fields.py`, `brief_checks.py` | the facts that a person must give, and their checks |
   | `test_*.py` | tests of the brief, guardrails, metrics and output columns |
   | `rules.md`, `data_dictionary.md`, `model_card_*.md` | documentation |

   `finish_model` learns everything else that the model needs, such as a threshold, from training rows
   only. It returns a `FittedModel`, whose settings are saved with the model.
3. The synthetic data needs a known pattern. The model must beat its baseline clearly for any seed.
4. Look for conditions on `cookiecutter.task` in the project files, and extend them.
5. In `tests/test_full.py`, add the output columns, and deliberate mistakes that the guardrail tests must
   notice. Add an answers file to `examples/` and the project to `.github/workflows/ci.yml`.

### Add a license

1. Download the official text, unchanged, to `{{ cookiecutter.__repo_name }}/licenses/<value>.txt`. Add its
   URL, pinned to a version if possible, the date and the checksum to `sources.json`.
2. Add the value to `license` and its prompt in `cookiecutter.json`, and to `answers.schema.json`. Add its
   name to `__license_name`, and its SPDX identifier, or a `LicenseRef-` one, to `__license_id`.
3. The post-generation hook replaces lines that start with `Copyright (c) `. Check that this is right for
   the new text.
4. If the README needs more information, as for Apache 2.0, add it there with an `{% if %}` block.
5. In `tests/helpers.py`, add it to `LICENSES`, and adapt the rotation. In `tests/test_generated.py`, add
   the words that must not appear without it.
6. Describe it in `AGENTS.md` and above, increase the version, and run all tests.

## Relation to Cookiecutter Data Science

The layout and conventions follow
[Cookiecutter Data Science](https://github.com/drivendataorg/cookiecutter-data-science) v2, but no
files were copied from it and its `ccds` package is not needed. The main differences:

- One fixed toolset (uv, ruff, pytest, mypy) instead of a choice, so agents get exact commands.
- A working example pipeline with evaluation, tracking and tests, instead of stubs.
- `configs/`, `project_brief.yaml`, `CUSTOMIZE.md` and `AGENTS.md` are new.
- Data, models and tracking files are ignored by content, so DVC pointer files can be committed.
