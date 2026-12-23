{% if cookiecutter.data_type not in ["tabular", "none"] and cookiecutter.framework == "pytorch" %}
{% include "data/media/tests/test_encoder.py" %}
{% endif %}
