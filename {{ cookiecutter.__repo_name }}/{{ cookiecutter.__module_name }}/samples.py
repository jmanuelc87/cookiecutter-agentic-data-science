{% if cookiecutter.data_type != "tabular" %}
{% include "data/" ~ cookiecutter.data_type ~ "/samples.py" %}
{% endif %}
