{% if cookiecutter.data_type not in ["tabular", "none"] %}
{% include "data/" ~ cookiecutter.data_type ~ "/samples.py" %}
{% endif %}
