{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set module = cookiecutter.__module_name %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set media = output != "text" %}
{% set dvc = cookiecutter.data_versioning == "dvc" %}
{% set files = pair != "T2T" %}
# {{ cookiecutter.project_name }}: instructions for agents

{{ cookiecutter.description }}

{{ pair }}: {{ input }} to {{ output }}, with PyTorch, {% if cookiecutter.tracking == "mlflow" %}MLflow{% else %}Weights & Biases (W&B){% endif %}{% if dvc %}, DVC{% endif %}{% if cookiecutter.docs == "mkdocs" %}, MkDocs{% endif %} and uv. The project trains this one direction from paired examples.

## Workflow

1. Read `project_brief.yaml`. If `status` is `demo`, ask the user for the missing facts and write them
   there, then set `status: ready`. Never invent consent, permission, licenses or review scores.
2. Complete the tasks in `CUSTOMIZE.md`, one at a time.
3. Run `make check` after each task and `make pipeline` at the end.{% if cookiecutter.docs == "mkdocs" %} Then run `make docs`.{% endif %}

4. Report the results from `reports/run.json`: the score, the baselines, `checks.wrong_input`,
   `checks.copying` and the human review, with your assumptions and the limitations. If `uses_input` is
   false, say first that the model ignores its input. Never judge quality from the loss.

A model trained from scratch is only good for tests and for small, simple domains. Tell the user that useful
results usually need {% if pretrained %}a pretrained model and a GPU{% else %}a pretrained model, which {{ pair }} does not support yet, and a GPU{% endif %}.

## Commands

| Command | Purpose |
|---|---|
| `make setup` | install the locked dependencies |
| `make setup-gpu`, `make gpu-check` | on Lightning.ai: install the CUDA build instead, then test it |
{% if pretrained %}
| `make fetch-model` | **people only**: download the pretrained model of `configs/training.yaml` |
{% endif %}
| `make data`, `make features` | check both sides of every pair, write `reports/data_report.json`; split the pairs |
| `make train` | train, and keep the checkpoint with the best generated outputs |
| `make evaluate` | generate outputs for test inputs, score them and run the checks |
| `make pipeline` | everything from data to evaluate |
| `make review` | **people only**: score outputs without knowing who made them |
| `make predict` | generate outputs for `data.scoring_path` in `data/generated/<run_id>` |
| `make lint`, `make typecheck`, `make test` | single checks; `make check` runs all three |
{% if cookiecutter.docs == "mkdocs" %}
| `make docs`, `make docs-serve` | strict build and local preview of the site |
{% endif %}
| `make promote` | **people only**{% if media %}; in a `ready` project it needs a complete human review{% endif %} |

{% if dvc %}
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
| `configs/training.yaml` | limits for size and length, network, training, generation |
| `configs/evaluation.yaml` | **protected** split and evaluation settings |
| `{{ module }}/dataset.py` | manifest, `SCHEMA`, checks |
| `{{ module }}/{{ input }}.py`{% if input != output %}, `{{ output }}.py`{% endif %} | everything about {{ {"text": "texts", "image": "images", "audio": "sounds"}[input] }}{% if input != output %} and {{ {"text": "texts", "image": "images", "audio": "sounds"}[output] }}{% endif %} |
| `{{ module }}/synthetic.py` | synthetic pairs and the reader that recognizes them |
| `{{ module }}/evaluation.py` | **protected** splits, leakage checks, metrics, baselines, checks |
| `{{ module }}/review.py` | page and scores of the human review |
| `{{ module }}/modeling/` | encoder, decoder, `fit` and `generate`{% if pretrained %}; pretrained models in `pretrained.py`{% endif %} |
| `{{ module }}/tracking.py` | the only module that imports {% if cookiecutter.tracking == "mlflow" %}`mlflow`{% else %}`wandb`{% endif %} |
| `tests/test_guardrails.py` | **protected** leakage, consent, copying and wrong-input tests |
| `reports/run.json` | complete record of the last evaluated run |

## Rules

- Do not change the split, metric or guardrail tests without explicit user approval, and do not weaken or skip
  a test to make it pass.
- Don't open, print, describe or upload real or generated media or texts without explicit user approval. Work
  with the manifest columns, the reports and synthetic pairs.
- Don't build anything that imitates a specific person without documented consent, or that hides that an
  output is generated. Keep the marks in the manifest{% if media %} and the files{% endif %}.
- Never remove pairs or files without showing `reports/data_report.json` first. Never edit `data/raw`.
- Training on generated files needs `generated_training_data_allowed: true` in the brief. Ask the user.
- Do not edit `LICENSE`, change the project license or remove third-party notices without explicit approval.
- Before you add a dependency, dataset or pretrained model, check its license and report terms that may
  conflict with the project's use. New dependencies go in `pyproject.toml`; then run `make setup`.
- Never commit data, models or secrets. Only the evaluate step reads the test set.
- When behavior changes, update docstrings, `references/data-dictionary.md` and `reports/model-card.md`. Refer
  to the generated results instead of typing metrics.
- Run commands through Make. A plain `uv run` or `uv sync` can replace the GPU build of PyTorch.

Ask for explicit user approval before you:

- run `make promote`, or fill in anything in the name of a reviewer
- download data or a model{% if pretrained %}, choose a pretrained model or run `make fetch-model`{% endif %}

- add a metric that downloads a model
- start or stop a cloud GPU, or copy data to one
{% if cookiecutter.tracking == "wandb" %}
- turn on W&B online mode or run `wandb sync`
{% else %}
- set `MLFLOW_TRACKING_URI` to another machine
{% endif %}
{% if dvc %}
- add or push to a DVC remote
{% endif %}
{% if cookiecutter.docs == "mkdocs" %}
- publish the documentation
{% endif %}
