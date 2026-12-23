{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set module = cookiecutter.__module_name %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set media = output != "text" %}
{% set dvc = cookiecutter.data_versioning == "dvc" %}
{% set files = pair != "T2T" %}
# Customize this project

Complete the tasks in this order. Each one is marked in the files with `AGENT:EXTEND <id>`. Search
for `AGENT:EXTEND` to find them, and delete a marker when its task is done.

Start with `project_brief.yaml`: the purpose, the rights to the inputs and to the outputs, and the people who
appear in them. The brief, `SCHEMA` and `make_synthetic_data` must always agree; change them together.

## `data-schema`

- **Goal:** `SCHEMA` describes every column of the manifest, and `make_synthetic_data` creates similar fake pairs.
- **Files:** `{{ module }}/dataset.py`, `{{ module }}/synthetic.py`, `project_brief.yaml`
- **Constraints:** never copy real pairs or IDs into the synthetic data. Add the group column of the brief.
  Real data has no `demo_concept`: remove it from `SCHEMA` last, because the tests use it for the demo.
- **Done when:** `make test` passes.

## `data-loading`

- **Goal:** the manifest lists the real pairs.{% if files %} Files are in{% if input != "text" %} `data/raw/inputs`{% endif %}{% if input != "text" and media %} and{% endif %}{% if media %} `data/raw/outputs`{% endif %}.{% endif %} New inputs have their own
  manifest in `data/raw/scoring`.
- **Files:** `{{ module }}/dataset.py`, `configs/training.yaml` (`raw_path` and `scoring_path`), {% if dvc %}`dvc.yaml`{% else %}`Makefile`{% endif %}

- **Constraints:** never write to `data/raw`. {% if dvc %}Delete the `demo_data` stage, then run
  `uv run --no-sync dvc add data/raw/manifest.csv{% if input != "text" %} data/raw/inputs{% endif %}{% if media %} data/raw/outputs{% endif %}`.{% else %}Delete the Makefile rule that writes the demo files.{% endif %}

  Show the user `reports/data_report.json` before you change the manifest.
- **Done when:** `make data` passes.

## `resource-limits`

- **Goal:** the limits for size and length suit the data, and nothing important is cut off.
- **Files:** `preprocessing` in `configs/training.yaml`
- **Constraints:** higher limits need more memory and time. Report the numbers of resized and cut samples from
  `reports/data_report.json` to the user.
- **Done when:** `make data` and `make features` pass.

## `network-architecture`

- **Goal:** the model and its settings suit the data.
- **Files:** `configs/training.yaml`, `{{ module }}/modeling/`
- **Constraints:** compare settings with the validation score, never on the test set. {% if pretrained %}A pretrained model needs
  the approval of the user; see `README.md`.{% else %}See "Add a pretrained model" below.{% endif %}

- **Done when:** `make test` and `make train` pass, and `uses_input` is true in `reports/run.json`.

## `error-analysis`

- **Goal:** the analysis covers the segments that matter for the purpose in the brief.
- **Files:** `{{ module }}/plots.py`
- **Constraints:** aggregated values only. Leave out small segments.
- **Done when:** `make evaluate` writes the analysis to `reports/error_analysis.json`.

## `plots`

- **Goal:** the figures answer the questions of the people who use the model.
- **Files:** `{{ module }}/plots.py`
- **Constraints:** save PNG files in `reports/figures`. Never show inputs, outputs or IDs.
- **Done when:** `make evaluate` writes the figures.

## `data-dictionary`

- **Goal:** every column is explained, and inputs and outputs have their source and their license or terms.
- **Files:** `references/data-dictionary.md`
- **Constraints:** never include real pairs. Ask the user for terms you cannot find.
- **Done when:** `make test` passes, because a test compares it with `SCHEMA`.

## `model-card`

- **Goal:** intended use, training data rights, evaluation, limits and risks of the real model are described.
- **Files:** `reports/model-card.md`
- **Constraints:** refer to `reports/run.json` instead of typing metrics.
- **Done when:** {% if cookiecutter.docs == "mkdocs" %}`make docs` passes and {% endif %}no sentence about the demo remains.
{% if not pretrained %}

# Add a pretrained model

`model.source: pretrained` is rejected for {{ pair }}, because no single model does this well. Combine three parts, and
ask the user before you choose or download anything:

1. **Encoder:** a pretrained {{ input }} encoder with frozen weights. It replaces `Encoder` and returns its sequence of
   vectors.
2. **Adapter:** a small trained network, for example two linear layers, that turns these vectors into the ones that
   the decoder expects. Only this part, and perhaps LoRA weights in the decoder, is trained.
3. **Decoder:** a pretrained model that creates {{ {"text": "text", "image": "images", "audio": "audio"}[output] }} and accepts such vectors as its condition.

Put them in `{{ module }}/modeling/pretrained.py`, with the methods `loss` and `generate` of `Network`, and set
`requires_grad` only for the trained parts: `R2RModel` then trains and saves only those. Keep the rules for
pretrained models: a full commit hash, `safetensors` only, no remote code, a recorded license, and any safety checker
turned on.
{% endif %}
