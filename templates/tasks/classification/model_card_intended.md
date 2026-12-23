{% if cookiecutter.data_type == "tabular" %}
- **Predicts:** whether a fictional customer cancels, with a probability for each class.
{% else %}
- **Predicts:** {{ {"image": "whether an artificial image shows a circle or a square", "text": "whether an invented opinion is good or bad", "audio": "whether an artificial tone has overtones"}[cookiecutter.data_type] }}, with a probability for each class.
{% endif %}
