        ("purpose", "DEMO: something"),
{% if cookiecutter.data_type == "tabular" %}
        ("features", ["demo_feature"]),
{% endif %}
{% if cookiecutter.data_type == "tabular" %}
        ("id_columns", ["demo_id"]),
{% else %}
        ("usage_permission", "DEMO: somebody"),
{% endif %}
        ("reviewer", "DEMO: somebody"),
