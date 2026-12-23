        "purpose": "Plan one maintenance visit for each group of machines.",
{% if cookiecutter.data_type == "tabular" %}
        "features": ["age", "load"],
{% endif %}
        "number_of_groups": {"minimum": 2, "maximum": 5},
        "minimum_group_size": 0.1,
        "assign_new_rows": True,
