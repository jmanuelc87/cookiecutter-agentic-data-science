# Model card

<!-- AGENT:EXTEND model-card -->

This describes the demo model, which was trained on synthetic data. **Do not use it for real
decisions.**

## Intended use

{% include "tasks/" ~ cookiecutter.task ~ "/model_card_intended.md" %}
- **Supports the decision:** see `decision_supported` in `project_brief.yaml`.
- **Not for:** anything outside this demo.

## Data

A seeded synthetic dataset, described in the data dictionary. It contains no real people.

{% include "tasks/" ~ cookiecutter.task ~ "/model_card_body.md" %}

## License and data terms

- **Project license:** {{ cookiecutter.__license_name }}
- **Copyright:** {{ cookiecutter.__copyright }}
- **Data terms:** the synthetic demo data has no third-party terms. The data dictionary lists the
  source and terms of each dataset.

## Limits and risks

- Synthetic data says nothing about real performance.
{% if cookiecutter.task in ["forecasting", "anomaly_detection", "clustering"] %}
{% include "tasks/" ~ cookiecutter.task ~ "/model_card_limits.md" %}
{% endif %}
- Name here the groups or situations in which the model is weak or could cause harm.
