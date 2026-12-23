{% if cookiecutter.data_type == "tabular" %}
- **Finds:** payments of a fictional shop that look unusual, so a person can check them.
{% else %}
- **Finds:** {{ {"image": "artificial images", "text": "invented texts", "audio": "artificial recordings"}[cookiecutter.data_type] }} that are unusual, so a person can check them.
{% endif %}
