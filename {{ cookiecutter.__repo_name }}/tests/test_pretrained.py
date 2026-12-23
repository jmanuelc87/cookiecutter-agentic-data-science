{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
{% include "data/media/tests/test_pretrained.py" %}
{% endif %}
