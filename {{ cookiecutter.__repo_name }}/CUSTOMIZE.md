# Customize this project

Complete the tasks in this order. Each one is marked in the files with `AGENT:EXTEND <id>`. Search
for `AGENT:EXTEND` to find them, and delete a marker when its task is done.

Start with `project_brief.yaml`. The tests use its columns, so the brief, `SCHEMA` and
`make_synthetic_data` must always agree; change them together.

## `data-schema`

- **Goal:** `SCHEMA` describes every raw column, and `make_synthetic_data` creates similar fake rows.
- **Files:** `{{ cookiecutter.__module_name }}/dataset.py`, `project_brief.yaml`
- **Constraints:** never copy real rows or real IDs into the synthetic data. {{ {
  "forecasting": "The series must\n  have a pattern, so that a model can learn something.",
  "anomaly_detection": "Some rows must be\n  clearly unusual, so that the tests can check the detector.",
  "clustering": "The rows must\n  form clear groups. Return the true groups only from `synthetic_groups`, never as a column.",
}.get(cookiecutter.task, "The target must depend\n  on some features, so that a model can learn something.") }}
- **Done when:** `make test` passes, once `features` below is adapted to the new columns too.

## `data-loading`

- **Goal:** `read_raw` loads the real raw data.
- **Files:** `{{ cookiecutter.__module_name }}/dataset.py`, `configs/training.yaml` (`raw_path` and `scoring_path`), {% if cookiecutter.data_versioning == "dvc" %}`dvc.yaml`{% else %}`Makefile`{% endif %}

- **Constraints:** never write to `data/raw`. {% if cookiecutter.data_versioning == "dvc" %}Add raw files with `uv run --no-sync dvc add data/raw/<file>`
  and delete the `demo_data` stage.{% else %}Delete the Makefile rule that writes the demo files.{% endif %}

- **Done when:** `make data` passes.

## `features`

- **Goal:** `build_features` creates useful inputs for the model.
- **Files:** `{{ cookiecutter.__module_name }}/features.py`
{% if cookiecutter.task == "forecasting" %}
- **Constraints:** use only values up to the forecast origin, and later values only for columns in
  `known_in_advance`. Anything learned from several series goes in `build_preprocessor`.
{% elif cookiecutter.task == "clustering" %}
- **Constraints:** use only values from the same row. List the features that decide the groups in
  `project_brief.yaml`. Anything learned from several rows goes in `build_preprocessor`.
{% else %}
- **Constraints:** use only values from the same row that are known at prediction time. Anything
  learned from several rows goes in `build_preprocessor`.
{% endif %}
- **Done when:** `make test` and `make features` pass.

{% if cookiecutter.framework == "pytorch" %}
## `network-architecture`

- **Goal:** the network and its settings suit the data.
- **Files:** `{{ cookiecutter.__module_name }}/modeling/network.py`, `configs/training.yaml`
- **Constraints:** compare candidates with cross-validation, never on the test set. Return every
  constructor argument from `{{ {"forecasting": "WindowForecaster", "anomaly_detection": "AutoencoderDetector"}.get(cookiecutter.task, "TabularEstimator") }}.architecture`, so the model can be reloaded.
- **Done when:** `make test` and `make train` pass.
{% else %}
## `model`

- **Goal:** the candidates suit the data.
- **Files:** `{{ cookiecutter.__module_name }}/modeling/model.py`, `configs/training.yaml`
{% if cookiecutter.task == "forecasting" %}
- **Constraints:** compare candidates with backtesting, never on the test set. Every estimator needs a
  fixed seed and the scikit-learn interface. Do not hold out random rows for early stopping.
{% elif cookiecutter.task == "anomaly_detection" %}
- **Constraints:** never fit on labels or compare on the test set. Every detector needs a fixed seed and
  `score_samples`, where lower means more unusual, as in scikit-learn. Without labels, keep one candidate.
{% elif cookiecutter.task == "clustering" %}
- **Constraints:** never choose the number of groups on the test set. Every model needs a fixed seed, the
  scikit-learn interface and, if the brief requires it, a way to assign new rows.
{% else %}
- **Constraints:** compare candidates with cross-validation, never on the test set. Every estimator
  needs a fixed seed and the scikit-learn interface.
{% endif %}
- **Done when:** `make test` and `make train` pass.
{% endif %}

## `error-analysis`

{% if cookiecutter.task == "clustering" %}
- **Goal:** the analysis shows whether the groups describe unseen rows well enough for the brief.
{% else %}
- **Goal:** the analysis covers the segments that matter for the decision in the brief.
{% endif %}
- **Files:** `{{ cookiecutter.__module_name }}/plots.py`
- **Constraints:** aggregated values only. Leave out small {{ "groups" if cookiecutter.task == "clustering" else "segments" }}.
- **Done when:** `make evaluate` writes the analysis to `reports/error_analysis.json`.

## `plots`

- **Goal:** the figures answer the questions of the people who use the model.
- **Files:** `{{ cookiecutter.__module_name }}/plots.py`
- **Constraints:** save PNG files in `reports/figures`. Never show single rows or IDs.
- **Done when:** `make evaluate` writes the figures.

## `data-dictionary`

- **Goal:** every raw column and every feature is explained, and every dataset has its source and its
  license or terms of use.
- **Files:** `references/data-dictionary.md`
- **Constraints:** never include real data rows. Ask the user for terms you cannot find.
- **Done when:** `make test` passes, because a test compares it with `SCHEMA`.

## `model-card`

- **Goal:** intended use, data, data terms, limits and risks of the real model are described.
- **Files:** `reports/model-card.md`
- **Constraints:** refer to `reports/run.json` instead of typing metrics.
- **Done when:** {% if cookiecutter.docs == "mkdocs" %}`make docs` passes and {% endif %}no sentence about the demo remains.
{% if cookiecutter.task == "clustering" %}

## `group-names`

- **Goal:** every group has a short, neutral name that helps the people who use it.
- **Files:** `reports/model-card.md`
- **Constraints:** propose names from `reports/group_profiles.md`, then ask the user to approve them. Never
  write a name without approval. Name the model version, because numbers change after training.
- **Done when:** the user has approved every name.
{% endif %}
