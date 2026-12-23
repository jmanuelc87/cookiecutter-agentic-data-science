{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/model.py" %}
{% else %}
{% include "tasks/" ~ cookiecutter.task ~ "/model.py" %}
{% endif %}
