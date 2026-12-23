{% if cookiecutter.task == "r2r" %}
{% if cookiecutter.__r2r_pair in ["T2T", "I2T", "A2T", "T2I"] %}
{% include "tasks/r2r/tests/test_pretrained.py" %}
{% endif %}
{% else %}
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
{% include "data/media/tests/test_pretrained.py" %}
{% endif %}
{% endif %}
