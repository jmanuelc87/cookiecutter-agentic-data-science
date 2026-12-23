{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/network.py" %}
{% else %}
{% include "data/" ~ ("tabular" if cookiecutter.data_type == "tabular" else "media") ~ "/network.py" %}
{% endif %}
