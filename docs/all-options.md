# All options

You choose the options once, before the project is generated. `answers.json` contains them as text in quotes. Only
`project_name` is required; a missing option uses its default.

--8<-- "generated/options/overview.md"

These rules apply to every option:

- An unknown name is an error, and the message suggests the closest valid one.
- Text must not contain template syntax: `{{`, `{%` or `{#`.
- An existing folder is never changed.

`scripts/generate.py` checks them all. The [interactive way](index.md#quickstart) checks less.

This is a mistake that the wrapper finds, with a misspelled option and a task that does not exist:

```console
--8<-- "generated/output/wrong-answers.txt"
```

## `project_name`

The folder and the package get their names from this. "Customer Churn" gives the folder `customer-churn` and the
package `customer_churn`.

--8<-- "generated/options/project_name.md"

The package name must not be a Python keyword, or clash with the standard library, a dependency or a project
folder. "Data" and "Pandas", for example, are rejected.

## `description`

One sentence about the project. It appears in the README, `AGENTS.md`, `pyproject.toml` and the documentation.

--8<-- "generated/options/description.md"

## `author_name`

A person or a team.

--8<-- "generated/options/author_name.md"

## `github_owner`

The GitHub user or team that must approve changes to the protected files. The template writes them to
`.github/CODEOWNERS`.

--8<-- "generated/options/github_owner.md"

GitHub enforces this only after you turn on branch protection for `main` with **Require review from Code Owners**.

## `python_version`

uv installs this version if you do not have it.

--8<-- "generated/options/python_version.md"

## `data_type`

--8<-- "generated/options/data_type.md"

| `data_type` | Each example is | Tasks | `framework` |
|---|---|---|---|
| `tabular` | a row of a table, or a period of a time series | all except `r2r` | `sklearn`; `pytorch` except for clustering |
| `image` | one image file | all except forecasting and `r2r` | `pytorch` |
| `text` | one text, in the manifest or in a file | all except forecasting and `r2r` | `sklearn`, `pytorch` |
| `audio` | one recording: WAV, FLAC, OGG or MP3 | all except forecasting and `r2r` | `pytorch` |
| `none` | a pair of an input and an output | only `r2r` | `pytorch` |

With `r2r`, leave `data_type` out: the wrapper sets it to `none`. Each project has one data type, and contains nothing of the others. It cannot be changed later.
[Images, text and audio](data-types/index.md) helps to choose, and says which combinations are fully tested.

## `task`

--8<-- "generated/options/task.md"

For tabular data (the guides of [images](data-types/images.md), [text](data-types/text.md) and
[audio](data-types/audio.md) list their own models):

| `task` | Use it to | Models | Compared with |
|---|---|---|---|
| `classification` | predict one of two or more categories for each row | logistic regression, trees or a network | class frequencies |
| `regression` | predict a number for each row | linear model, trees or a network | training median |
| `forecasting` | predict the next periods of one or many related series | gradient boosting or a network on past values | last value, seasonal naive |
| `anomaly_detection` | find unusual rows, with or without labels for evaluation | Isolation Forest or an autoencoder | robust z-score, random scores |
| `clustering` | discover groups of rows | k-means | the same model on shuffled data |
| `r2r` | turn one text, image or sound into another | an encoder and a decoder, or a pretrained model | the output of the most similar training input |

Each project has one task, and contains nothing of the others. Choose with care: it cannot be changed
later. [Choose a task](https://github.com/jmanuelc87/cookiecutter-agentic-data-science/blob/main/AGENTS.md#choose-a-task)
helps with unclear cases. Not supported: several targets or labels
per row, probabilistic or hierarchical forecasts, and anomalies within sequences.

Without labels, anomalies are findings for a person to review, and so are the groups of a clustering
project. Their results never claim to be proven.

Metrics for the brief:

| `task` | `primary_metric` |
|---|---|
| `classification` | `roc_auc`, `average_precision`, `f1`, `accuracy`, `balanced_accuracy`, `log_loss`, `mean_cost` |
| `regression` | `r2`, `mae`, `rmse` |
| `forecasting` | `mae`, `rmse`, `wape`, `mase` |
| `anomaly_detection` | with labels `average_precision`, `precision_at_budget`, `recall_at_budget`; without labels `seed_stability`, `resample_stability` |
| `clustering` | `silhouette`, `davies_bouldin`, `stability` |
| `r2r` | text: `chrf`, `exact_match`, and `wer` or `cer` for speech; aligned images: `mae`, `psnr`, `ssim`; aligned sounds: `logmel_distance`, `si_sdr`; other images and sounds: `human_review` |

## `input_resource`

What goes into an `r2r` model. With any other task, it must be `none`.

--8<-- "generated/options/input_resource.md"

## `output_resource`

What comes out of an `r2r` model. With any other task, it must be `none`.

--8<-- "generated/options/output_resource.md"

`r2r` needs both. They can be equal, for example text to text for a translation. [Resource to resource](r2r/index.md) explains
the nine pairs.

## `framework`

--8<-- "generated/options/framework.md"

Images, audio and `r2r` need `pytorch`, and clustering of tabular data needs `sklearn`. With `pytorch`, the project also gets
`make setup-gpu` and `make gpu-check`, and `make fetch-model` for images, text and audio. PyTorch projects still use
scikit-learn for metrics and simple baselines.

## `tracking`

--8<-- "generated/options/tracking.md"

Both start without an account and store runs in `.tracking/`. Promotion with `wandb` needs online mode.

## `data_versioning`

--8<-- "generated/options/data_versioning.md"

The Make commands are the same in both cases. Both skip steps whose inputs did not change.

## `docs`

--8<-- "generated/options/docs.md"

This is the documentation of your project, not this site. Nothing publishes it automatically.

## `license`

--8<-- "generated/options/license.md"

| | `none` | `MIT` | `Apache-2.0` | `MITNC-1.0` |
|---|---|---|---|---|
| Others may use, change and share it | no permission granted | yes | yes | yes, except excluded parties |
| Commercial use | no permission granted | yes | yes | yes, except excluded parties |
| Explicit patent license | no | no | yes | no |
| OSI-approved open source | no | yes | yes | no |
| Must travel with copies | not applicable | copyright and license notice | license, notices and a statement of changes | copyright, license notice and Section 2, also for derived work |

- `none` creates no `LICENSE` file and marks the package so that PyPI rejects it.
- `MITNC-1.0` is MIT + No Claude License 1.0. Its Section 2 excludes Anthropic, PBC and related parties. It is not a
  non-commercial license.
- The template does not recommend a license. Read the
  [license texts](https://github.com/jmanuelc87/cookiecutter-agentic-data-science/tree/main/%7B%7B%20cookiecutter.__repo_name%20%7D%7D/licenses),
  and ask a lawyer about legal effects.

This covers your project only, not its dependencies or datasets.

## `copyright_holder`

--8<-- "generated/options/copyright_holder.md"

Placeholders such as "Your Name" are rejected if you choose a license.

## `copyright_year`

--8<-- "generated/options/copyright_year.md"
