# API reference

This page is generated from the docstrings and type hints in the source code.

::: {{ cookiecutter.__module_name }}.config

::: {{ cookiecutter.__module_name }}.brief

::: {{ cookiecutter.__module_name }}.dataset

{% if cookiecutter.data_type != "tabular" %}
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

::: {{ cookiecutter.__module_name }}.modeling.pretrained

{% endif %}
{% endif %}
::: {{ cookiecutter.__module_name }}.modeling.train

::: {{ cookiecutter.__module_name }}.modeling.predict
