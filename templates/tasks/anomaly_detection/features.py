{% if cookiecutter.data_type == "tabular" %}
{% include "data/tabular/features.py" %}
{% else %}
{% include "data/media/features.py" %}
{% endif %}
