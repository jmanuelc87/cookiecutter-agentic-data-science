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
SPLITS := data/processed/train.csv
MODEL := models/model/metadata.json
RESULTS := reports/run.json
PREDICTIONS := data/processed/predictions.csv
SETTINGS := project_brief.yaml $(PACKAGE)/brief.py $(PACKAGE)/config.py
RULES := configs/evaluation.yaml $(PACKAGE)/evaluation.py $(PACKAGE)/features.py
{% if cookiecutter.framework == "sklearn" %}
MODELING := $(PACKAGE)/modeling/model.py
{% else %}
MODELING := $(PACKAGE)/modeling/model.py $(PACKAGE)/modeling/network.py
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

features:  ## Build features and split into training and test data
	$(REPRO) features

train:  ## Select and train a model on the training data
	$(REPRO) train

evaluate:  ## Score the model and the baselines on the test data
	$(REPRO) evaluate

predict:  ## Apply the model to data.scoring_path
	$(REPRO) predict

pipeline: evaluate  ## Run everything from data to evaluate; FORCE=1 repeats unchanged steps

{% else %}
data: $(DATASET)  ## Validate the raw data

features: $(SPLITS)  ## Build features and split into training and test data

train: $(MODEL)  ## Select and train a model on the training data

evaluate: $(RESULTS)  ## Score the model and the baselines on the test data

predict: $(PREDICTIONS)  ## Apply the model to data.scoring_path

pipeline: evaluate  ## Run everything from data to evaluate

# Writes the synthetic dataset if it is missing. Delete this rule when you use real data.
data/raw/demo.csv data/raw/demo_scoring.csv:
	$(RUN) python -m $(PACKAGE).dataset demo

$(DATASET): $(RAW_DATA) $(SETTINGS) $(PACKAGE)/dataset.py configs/training.yaml
	$(RUN) python -m $(PACKAGE).dataset validate

$(SPLITS): $(DATASET) $(SETTINGS) $(RULES)
	$(RUN) python -m $(PACKAGE).features

$(MODEL): $(SPLITS) $(MODELING) $(PACKAGE)/modeling/train.py $(PACKAGE)/tracking.py configs/training.yaml
	$(RUN) python -m $(PACKAGE).modeling.train

$(RESULTS): $(MODEL) $(MODELING) $(PACKAGE)/plots.py $(PACKAGE)/tracking.py
	$(RUN) python -m $(PACKAGE).evaluation

$(PREDICTIONS): $(SCORING_DATA) $(MODEL) $(PACKAGE)/modeling/predict.py
	$(RUN) python -m $(PACKAGE).modeling.predict

{% endif %}
{% if cookiecutter.framework == "pytorch" %}
setup-gpu:  ## Install the CUDA build of PyTorch; use this on Lightning.ai instead of setup
	uv sync --no-group cpu --group gpu
{% if cookiecutter.data_versioning == "dvc" %}
	@git rev-parse --is-inside-work-tree >/dev/null 2>&1 || git init
{% endif %}

gpu-check:  ## Show the GPU setup and run one tiny training step on CUDA
	$(RUN) python -m $(PACKAGE).modeling.network gpu-check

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
