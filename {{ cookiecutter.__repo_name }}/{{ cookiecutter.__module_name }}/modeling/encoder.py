{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/encoder.py" %}
{% else %}
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
{% include "data/media/encoder.py" %}
{% endif %}
{% endif %}
