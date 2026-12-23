{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/tests/test_network.py" %}
{% else %}
{% include "data/" ~ ("tabular" if cookiecutter.data_type == "tabular" else "media/tests") ~ "/test_network.py" %}
{% endif %}
