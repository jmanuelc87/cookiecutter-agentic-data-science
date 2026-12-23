{% if cookiecutter.task == "r2r" %}
{% include "tasks/r2r/features.py" %}
{% else %}
{% include "tasks/" ~ cookiecutter.task ~ "/features.py" %}
{% endif %}
