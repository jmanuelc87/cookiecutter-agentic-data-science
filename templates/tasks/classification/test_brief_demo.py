        ("target_column", "demo_target"),
{% if cookiecutter.data_type == "tabular" %}
        ("id_columns", ["demo_id"]),
{% else %}
        ("usage_permission", "DEMO: somebody"),
{% endif %}
