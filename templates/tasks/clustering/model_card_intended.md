{% if cookiecutter.data_type == "tabular" %}
- **Finds:** groups of fictional customers that behave alike.
{% else %}
- **Finds:** groups of {{ {"image": "artificial images", "text": "invented texts", "audio": "artificial recordings"}[cookiecutter.data_type] }} that are alike.
{% endif %}
