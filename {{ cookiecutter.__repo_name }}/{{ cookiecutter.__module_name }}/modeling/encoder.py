{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
{% include "data/media/encoder.py" %}
{% endif %}
