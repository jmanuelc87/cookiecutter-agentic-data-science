{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/plots.py" %}
{% else %}
{% include "tasks/" ~ cookiecutter.task ~ "/plots.py" %}
{% endif %}
