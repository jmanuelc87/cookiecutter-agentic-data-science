{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/docs/customize.md" %}
{% else %}
# Customize this project

Complete the tasks in this order. Each one is marked in the files with `AGENT:EXTEND <id>`. Search
for `AGENT:EXTEND` to find them, and delete a marker when its task is done.

Start with `project_brief.yaml`. The tests use its columns, so the brief, `SCHEMA` and
`make_synthetic_data` must always agree; change them together.

## `data-schema`

{% if cookiecutter.data_type == "tabular" %}
- **Goal:** `SCHEMA` describes every raw column, and `make_synthetic_data` creates similar fake rows.
{% else %}
- **Goal:** `SCHEMA` describes every column of the manifest, and `make_synthetic_data` and `make_sample`
  create similar fake samples.
{% endif %}
- **Files:** `{{ cookiecutter.__module_name }}/dataset.py`{% if cookiecutter.data_type != "tabular" %}, `{{ cookiecutter.__module_name }}/samples.py`{% endif %}, `project_brief.yaml`
- **Constraints:** never copy real {{ "rows" if cookiecutter.data_type == "tabular" else "samples" }} or real IDs into the synthetic data. {{ {
  "forecasting": "The series must\n  have a pattern, so that a model can learn something.",
  "anomaly_detection": "Some rows must be\n  clearly unusual, so that the tests can check the detector.",
  "clustering": "The rows must\n  form clear groups. Return the true groups only from `synthetic_groups`, never as a column.",
}.get(cookiecutter.task, "The target must depend\n  on some features, so that a model can learn something." if cookiecutter.data_type == "tabular" else "The target must\n  depend on the content, so that a model can learn something.") }}
- **Done when:** `make test` passes, once `features` below is adapted to the new columns too.

## `data-loading`

{% if cookiecutter.data_type == "tabular" %}
- **Goal:** `read_raw` loads the real raw data.
{% else %}
- **Goal:** the manifest lists the real samples{% if cookiecutter.data_type == "text" %}, and texts in files are{% else %}, whose files are{% endif %} in `data/raw/files`. New samples to score
  have their own manifest and files in `data/raw/scoring`.
{% endif %}
- **Files:** `{{ cookiecutter.__module_name }}/dataset.py`, `configs/training.yaml` (`raw_path` and `scoring_path`), {% if cookiecutter.data_versioning == "dvc" %}`dvc.yaml`{% else %}`Makefile`{% endif %}

- **Constraints:** never write to `data/raw`. {% if cookiecutter.data_versioning == "dvc" and cookiecutter.data_type != "tabular" %}Delete the `demo_data` stage, then run
  `uv run --no-sync dvc add data/raw/manifest.csv data/raw/files`. Never add all of `data/raw`, because Git
  tracks a file in it. Show the user `reports/data_report.json` before you change the manifest.{% elif cookiecutter.data_versioning == "dvc" %}Add raw files with `uv run --no-sync dvc add data/raw/<file>`
  and delete the `demo_data` stage.{% elif cookiecutter.data_type != "tabular" %}Delete the Makefile rule that writes the demo files.
  Show the user `reports/data_report.json` before you change the manifest.{% else %}Delete the Makefile rule that writes the demo files.{% endif %}

- **Done when:** `make data` passes.

## `features`

{% if cookiecutter.data_type == "tabular" %}
- **Goal:** `build_features` creates useful inputs for the model.
{% else %}
- **Goal:** the {{ {"image": "size, shape and color mode", "text": "cleaning and maximum length", "audio": "sample rate, clip length and channels"}[cookiecutter.data_type] }} suit the {{ {"image": "images", "text": "texts", "audio": "recordings"}[cookiecutter.data_type] }}, and `build_features` adds other columns that the
  analysis needs.
{% endif %}
- **Files:** `{{ cookiecutter.__module_name }}/features.py`{% if cookiecutter.data_type != "tabular" %}, `preprocessing` in `configs/training.yaml`{% endif %}

{% if cookiecutter.task == "forecasting" %}
- **Constraints:** use only values up to the forecast origin, and later values only for columns in
  `known_in_advance`. Anything learned from several series goes in `build_preprocessor`.
{% elif cookiecutter.data_type != "tabular" %}
- **Constraints:** use only the sample itself. Split original files before you cut them into parts, so all
  parts of one file stay together. Anything learned from several samples goes in `build_preprocessor`{% if cookiecutter.framework == "pytorch" %} or
  `Inputs.fit`{% endif %}.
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
{% if cookiecutter.data_type == "tabular" %}
- **Files:** `{{ cookiecutter.__module_name }}/modeling/network.py`, `configs/training.yaml`
- **Constraints:** compare candidates with cross-validation, never on the test set. Return every
  constructor argument from `{{ {"forecasting": "WindowForecaster", "anomaly_detection": "AutoencoderDetector"}.get(cookiecutter.task, "TabularEstimator") }}.architecture`, so the model can be reloaded.
{% else %}
- **Files:** `{{ cookiecutter.__module_name }}/modeling/encoder.py`, `configs/training.yaml`
- **Constraints:** compare candidates on the validation split, never on the test set, and always with
  `baseline_simple`. Try the small network first. A pretrained model needs the approval of the user; see
  `README.md`.
{% endif %}
- **Done when:** `make test` and `make train` pass.
{% if cookiecutter.data_type != "tabular" %}

## `augmentation`

- **Goal:** random changes of training samples make the model more robust.
- **Files:** `configs/training.yaml`, `augment` in `{{ cookiecutter.__module_name }}/modeling/encoder.py`
- **Constraints:** never change the meaning of a sample. {{ {"image": "Flips, rotations and color changes can do that, for\n  example with digits, text or medical images", "text": "Replacing words or translating can do that", "audio": "Another speed or pitch can do that"}[cookiecutter.data_type] }}: ask the user first. Only training samples are changed.
- **Done when:** `make test` and `make train` pass.
{% endif %}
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
{% if cookiecutter.data_type == "tabular" %}
- **Constraints:** compare candidates with cross-validation, never on the test set. Every estimator
  needs a fixed seed and the scikit-learn interface.
{% else %}
- **Constraints:** compare candidates on the validation split, never on the test set. Every
  estimator needs a fixed seed and the scikit-learn interface.
{% endif %}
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
{% endif %}
