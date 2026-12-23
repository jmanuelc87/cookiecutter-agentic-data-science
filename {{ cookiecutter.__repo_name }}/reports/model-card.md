# Model card

<!-- AGENT:EXTEND model-card -->

This describes the demo model, which was trained on synthetic data. **Do not use it for real
decisions.**

## Intended use

- **Predicts:** {% if cookiecutter.task == "classification" %}whether a fictional customer cancels{% else %}how much a fictional customer spends next month{% endif %}.
- **Supports the decision:** see `decision_supported` in `project_brief.yaml`.
- **Not for:** anything outside this demo.

## Data

A seeded synthetic dataset, described in the data dictionary. It contains no real people.

## Model

Cross-validation on the training data chooses one of the candidates in `configs/training.yaml`.
{% if cookiecutter.framework == "pytorch" %}
Each candidate is a small neural network. It is compared with a dummy model and a linear model.
Results can differ slightly between CPU, MPS and CUDA.
{% else %}
It is compared with a dummy model.
{% endif %}

## Results

`reports/run.json` holds the metrics of the last run and `reports/error_analysis.json` the errors by
segment. Do not copy numbers into this file.

## License and data terms

- **Project license:** {{ cookiecutter.__license_name }}
- **Copyright:** {{ cookiecutter.__copyright }}
- **Data terms:** the synthetic demo data has no third-party terms. The data dictionary lists the
  source and terms of each dataset.

## Limits and risks

- Synthetic data says nothing about real performance.
- Name here the groups or situations in which the model is weak or could cause harm.
