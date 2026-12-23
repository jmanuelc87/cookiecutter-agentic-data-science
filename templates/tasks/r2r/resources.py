{% set order = [[cookiecutter.input_resource, "input_kind"], [cookiecutter.output_resource, "output_kind"]] | sort %}
"""The two resources of this {{ cookiecutter.__r2r_pair }} project: what goes in and what comes out.

Both modules offer the same functions, so the rest of the project does not depend on the type.
"""

{% for module, name in order %}
from . import {{ module }} as {{ name }}
{% endfor %}

PAIR = "{{ cookiecutter.__r2r_pair }}"

__all__ = ["PAIR", "input_kind", "output_kind"]
