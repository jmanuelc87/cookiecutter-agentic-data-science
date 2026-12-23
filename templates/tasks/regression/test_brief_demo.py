        ("target_column", "demo_target"),
        ("target_unit", "DEMO: euros"),
{% if cookiecutter.data_type == "tabular" %}
        ("id_columns", ["demo_id"]),
{% else %}
        ("usage_permission", "DEMO: somebody"),
{% endif %}
