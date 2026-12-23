{% if cookiecutter.data_type == "tabular" %}
{% include "data/tabular/dataset.py" %}
{% else %}
{% include "data/media/dataset.py" %}
{% endif %}
