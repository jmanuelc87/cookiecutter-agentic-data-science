{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/docs/model_card.md" %}
{% else %}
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
{% if cookiecutter.data_type != "tabular" %}
`project_brief.yaml` states whether the data shows, names or records people, who allows its use, and
{{ "the languages of the texts" if cookiecutter.data_type == "text" else "the recording conditions" }}.
{% endif %}

{% include "tasks/" ~ cookiecutter.task ~ "/model_card_body.md" %}

## License and data terms

- **Project license:** {{ cookiecutter.__license_name }}
- **Copyright:** {{ cookiecutter.__copyright }}
- **Data terms:** the synthetic demo data has no third-party terms. The data dictionary lists the
  source and terms of each dataset.
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
- **Pretrained model:** none; the network was trained from scratch. If this changes, write the model ID,
  the full commit hash and the license here.
{% endif %}

## Limits and risks

- Synthetic data says nothing about real performance.
{% if cookiecutter.task in ["forecasting", "anomaly_detection", "clustering"] %}
{% include "tasks/" ~ cookiecutter.task ~ "/model_card_limits.md" %}
{% endif %}
{% if cookiecutter.data_type != "tabular" %}
- {{ {"image": "Cameras, light and places", "text": "Languages, dialects and topics", "audio": "Microphones, rooms and noise"}[cookiecutter.data_type] }} that are missing in the training data can cause errors.
{% endif %}
- Name here the groups or situations in which the model is weak or could cause harm.
{% endif %}
