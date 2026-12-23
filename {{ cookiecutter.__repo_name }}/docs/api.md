# API reference

This page is generated from the docstrings and type hints in the source code.

::: {{ cookiecutter.__module_name }}.config

::: {{ cookiecutter.__module_name }}.brief

::: {{ cookiecutter.__module_name }}.dataset

{% if cookiecutter.task == "r2r" %}
{% for name in ["resources", "files"] + ([cookiecutter.input_resource, cookiecutter.output_resource] | unique | sort) + ["synthetic", "review"] %}
::: {{ cookiecutter.__module_name }}.{{ name }}

{% endfor %}
{% elif cookiecutter.data_type != "tabular" %}
::: {{ cookiecutter.__module_name }}.samples

{% endif %}
::: {{ cookiecutter.__module_name }}.features

::: {{ cookiecutter.__module_name }}.evaluation

::: {{ cookiecutter.__module_name }}.tracking

::: {{ cookiecutter.__module_name }}.plots

::: {{ cookiecutter.__module_name }}.docs_results

::: {{ cookiecutter.__module_name }}.modeling.model

{% if cookiecutter.framework == "pytorch" %}
::: {{ cookiecutter.__module_name }}.modeling.network

{% if cookiecutter.data_type != "tabular" %}
::: {{ cookiecutter.__module_name }}.modeling.encoder

{% if cookiecutter.task == "r2r" %}
::: {{ cookiecutter.__module_name }}.modeling.decoder

{% endif %}
{% if cookiecutter.task != "r2r" or cookiecutter.__r2r_pair in ["T2T", "I2T", "A2T", "T2I"] %}
::: {{ cookiecutter.__module_name }}.modeling.pretrained

{% endif %}
{% endif %}
{% endif %}
::: {{ cookiecutter.__module_name }}.modeling.train

::: {{ cookiecutter.__module_name }}.modeling.predict
