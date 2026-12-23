{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/evaluation.py" %}
{% else %}
{% include "tasks/" ~ cookiecutter.task ~ "/evaluation.py" %}
{% endif %}
