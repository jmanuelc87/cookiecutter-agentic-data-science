{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/dataset.py" %}
{% else %}
{% include "tasks/" ~ cookiecutter.task ~ "/dataset.py" %}
{% endif %}
