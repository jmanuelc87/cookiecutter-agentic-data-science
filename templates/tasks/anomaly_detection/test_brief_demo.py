        ("label_column", "demo_label"),
{% if cookiecutter.data_type == "tabular" %}
        ("id_columns", ["demo_id"]),
{% else %}
        ("usage_permission", "DEMO: somebody"),
{% endif %}
        ("reviewer", "DEMO: somebody"),
