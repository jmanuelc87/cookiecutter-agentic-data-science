{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/tests/test_evaluation.py" %}
{% else %}
{% include "tasks/" ~ cookiecutter.task ~ "/test_evaluation.py" %}
{% endif %}
