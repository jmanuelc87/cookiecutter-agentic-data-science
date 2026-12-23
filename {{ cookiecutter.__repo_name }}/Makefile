{% set r2r = cookiecutter.task == "r2r" %}
{% set files = cookiecutter.data_type != "tabular" and cookiecutter.__r2r_pair != "T2T" %}
{% set pretrained = cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" and (not r2r or cookiecutter.__r2r_pair in ["T2T", "I2T", "A2T", "T2I"]) %}
# Only the setup commands change the environment. The others use --no-sync.
RUN := uv run --no-sync
PACKAGE := {{ cookiecutter.__module_name }}
{% if cookiecutter.data_versioning == "dvc" %}
REPRO := $(RUN) dvc repro $(if $(FORCE),--force)
{% else %}

# Real file dependencies: Make skips steps whose inputs did not change.
# Repeat unchanged steps with: make -B pipeline
RAW_DATA := $(shell sed -n 's/^  raw_path: *//p' configs/training.yaml)
SCORING_DATA := $(shell sed -n 's/^  scoring_path: *//p' configs/training.yaml)
DATASET := data/interim/dataset.csv
{% if cookiecutter.data_type != "tabular" and cookiecutter.__r2r_pair != "T2T" %}
# Files that were added, changed or removed after the last run of a step. A folder changes when a file
# in it is added or removed. Without a folder, GNU find would search the whole project.
changed = $(if $(and $(wildcard $(1)),$(wildcard $(2))),$(shell find $(wildcard $(1)) -newer $(2) 2>/dev/null | head -n 1))
{% if r2r %}
RAW_FILES = $(if $(call changed,$(addprefix $(dir $(RAW_DATA)),inputs outputs),$(DATASET)),FORCE)
SCORING_FILES = $(if $(call changed,$(dir $(SCORING_DATA))inputs,$(PREDICTIONS)),FORCE)
{% else %}
RAW_FILES = $(if $(call changed,$(dir $(RAW_DATA))files,$(DATASET)),FORCE)
SCORING_FILES = $(if $(call changed,$(dir $(SCORING_DATA))files,$(PREDICTIONS)),FORCE)
{% endif %}
{% endif %}
SPLITS := data/processed/train.csv
MODEL := models/model/metadata.json
RESULTS := reports/run.json
PREDICTIONS := {{ "data/generated/latest.txt" if r2r else "data/processed/predictions.csv" }}
SETTINGS := project_brief.yaml $(PACKAGE)/brief.py $(PACKAGE)/config.py
{% if r2r %}
KINDS := $(addprefix $(PACKAGE)/,resources.py files.py synthetic.py{% for name in ["text", "image", "audio"] if name in [cookiecutter.input_resource, cookiecutter.output_resource] %} {{ name }}.py{% endfor %})
RULES := configs/evaluation.yaml $(PACKAGE)/evaluation.py $(PACKAGE)/features.py $(KINDS)
{% elif cookiecutter.data_type == "tabular" %}
RULES := configs/evaluation.yaml $(PACKAGE)/evaluation.py $(PACKAGE)/features.py
{% else %}
RULES := configs/evaluation.yaml $(PACKAGE)/evaluation.py $(PACKAGE)/features.py $(PACKAGE)/samples.py
{% endif %}
{% if cookiecutter.framework == "sklearn" %}
MODELING := $(PACKAGE)/modeling/model.py
{% elif cookiecutter.data_type == "tabular" %}
MODELING := $(PACKAGE)/modeling/model.py $(PACKAGE)/modeling/network.py
{% elif r2r %}
MODELING := $(addprefix $(PACKAGE)/modeling/,model.py network.py encoder.py decoder.py{% if pretrained %} pretrained.py{% endif %})
{% else %}
MODELING := $(addprefix $(PACKAGE)/modeling/,model.py network.py encoder.py pretrained.py)
{% endif %}
{% endif %}

.DEFAULT_GOAL := help
.DELETE_ON_ERROR:
{% if cookiecutter.docs == "mkdocs" %}
.PHONY: docs docs-serve
{% endif %}
.PHONY: help setup data features train evaluate predict promote lint typecheck test check pipeline
{% if cookiecutter.framework == "pytorch" %}
.PHONY: setup-gpu gpu-check
{% endif %}
{% if pretrained %}
.PHONY: fetch-model
{% endif %}
{% if r2r %}
.PHONY: review
{% endif %}

help:  ## Show the available commands
	@awk -F ':.*  ## ' '/^[a-z-]+:.*  ## / {printf "%-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

{% if cookiecutter.data_versioning == "dvc" %}
setup:  ## Install the locked dependencies; run git init if needed, because DVC requires it
	uv sync
	@git rev-parse --is-inside-work-tree >/dev/null 2>&1 || git init
{% else %}
setup:  ## Install the locked dependencies
	uv sync
{% endif %}

{% if cookiecutter.data_versioning == "dvc" %}
data:  ## Validate the raw data
	$(REPRO) data

features:  ## {{ "Split the pairs into training, validation and test data" if r2r else "Build features and split into training and test data" }}
	$(REPRO) features

train:  ## {{ "Train the model and keep the best checkpoint" if r2r else "Select and train a model on the training data" }}
	$(REPRO) train

evaluate:  ## Score the model and the baselines on the test data
	$(REPRO) evaluate

predict:  ## {{ "Generate outputs for" if r2r else "Apply the model to" }} data.scoring_path
	$(REPRO) predict

pipeline: evaluate  ## Run everything from data to evaluate; FORCE=1 repeats unchanged steps

{% else %}
data: $(DATASET)  ## Validate the raw data

features: $(SPLITS)  ## {{ "Split the pairs into training, validation and test data" if r2r else "Build features and split into training and test data" }}

train: $(MODEL)  ## {{ "Train the model and keep the best checkpoint" if r2r else "Select and train a model on the training data" }}

evaluate: $(RESULTS)  ## Score the model and the baselines on the test data

predict: $(PREDICTIONS)  ## {{ "Generate outputs for" if r2r else "Apply the model to" }} data.scoring_path

pipeline: evaluate  ## Run everything from data to evaluate

# Writes the synthetic dataset if it is missing. Delete this rule when you use real data.
{{ "data/raw/demo.csv data/raw/demo_scoring.csv" if cookiecutter.data_type == "tabular" else "data/raw/manifest.csv data/raw/scoring/manifest.csv" }}:
	$(RUN) python -m $(PACKAGE).dataset demo

{% if r2r %}
$(DATASET): $(RAW_DATA){% if files %} $(RAW_FILES){% endif %} $(SETTINGS) $(PACKAGE)/dataset.py $(KINDS) configs/training.yaml
{% elif cookiecutter.data_type == "tabular" %}
$(DATASET): $(RAW_DATA) $(SETTINGS) $(PACKAGE)/dataset.py configs/training.yaml
{% else %}
$(DATASET): $(RAW_DATA) $(RAW_FILES) $(SETTINGS) $(PACKAGE)/dataset.py $(PACKAGE)/samples.py configs/training.yaml
{% endif %}
	$(RUN) python -m $(PACKAGE).dataset validate

$(SPLITS): $(DATASET) $(SETTINGS) $(RULES)
	$(RUN) python -m $(PACKAGE).features

$(MODEL): $(SPLITS) $(MODELING) $(PACKAGE)/modeling/train.py $(PACKAGE)/tracking.py configs/training.yaml
	$(RUN) python -m $(PACKAGE).modeling.train

$(RESULTS): $(MODEL) $(MODELING) $(PACKAGE)/plots.py{% if r2r %} $(PACKAGE)/review.py{% endif %} $(PACKAGE)/tracking.py
	$(RUN) python -m $(PACKAGE).evaluation

$(PREDICTIONS): $(SCORING_DATA){% if files %} $(SCORING_FILES){% endif %} $(MODEL) $(PACKAGE)/modeling/predict.py
	$(RUN) python -m $(PACKAGE).modeling.predict
{% if files %}

.PHONY: FORCE
FORCE:
{% endif %}

{% endif %}
{% if cookiecutter.framework == "pytorch" %}
setup-gpu:  ## Install the CUDA build of PyTorch; use this on Lightning.ai instead of setup
	uv sync --no-group cpu --group gpu
{% if cookiecutter.data_versioning == "dvc" %}
	@git rev-parse --is-inside-work-tree >/dev/null 2>&1 || git init
{% endif %}

gpu-check:  ## Show the GPU setup and run one tiny training step on CUDA
	$(RUN) python -m $(PACKAGE).modeling.network gpu-check

{% if pretrained %}
fetch-model:  ## Download the pretrained model of the settings (a person must confirm)
	@$(RUN) python -m $(PACKAGE).modeling.pretrained

{% endif %}
{% endif %}
{% if r2r %}
review:  ## Score outputs on a local page, without knowing who made them (people only)
	@$(RUN) python -m $(PACKAGE).review

{% endif %}
promote:  ## Make the evaluated candidate the champion (a person must confirm)
	@$(RUN) python -m $(PACKAGE).tracking

{% if cookiecutter.docs == "mkdocs" %}
docs:  ## Build the documentation site; warnings and broken links are errors
	$(RUN) python -m $(PACKAGE).docs_results
	$(RUN) mkdocs build --strict

docs-serve:  ## Preview the documentation site locally
	$(RUN) python -m $(PACKAGE).docs_results
	$(RUN) mkdocs serve

{% endif %}
lint:  ## Check code style
	$(RUN) ruff check .
	$(RUN) ruff format --check .

typecheck:  ## Check types
	$(RUN) mypy

test:  ## Run the tests with synthetic data
	$(RUN) pytest

check: lint typecheck test  ## Run lint, typecheck and test
