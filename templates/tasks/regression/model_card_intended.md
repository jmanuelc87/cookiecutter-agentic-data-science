{% if cookiecutter.data_type == "tabular" %}
- **Predicts:** how much a fictional customer spends next month.
{% else %}
- **Predicts:** {{ {"image": "the diameter of a shape in an artificial image", "text": "the rating that belongs to an invented opinion", "audio": "the pitch of an artificial tone"}[cookiecutter.data_type] }}.
{% endif %}
