{% if cookiecutter.data_type == "tabular" %}
        ({"features": []}, "features"),
        ({"features": ["age", "row_id"]}, "named more than once"),
        ({"features": ["age"], "split": {"strategy": "time", "column": "age"}}, "split.column"),
{% endif %}
        ({"number_of_groups": {"minimum": 1, "maximum": 5}}, "number_of_groups"),
        ({"number_of_groups": {"minimum": 6, "maximum": 5}}, "must not exceed"),
        ({"minimum_group_size": 0.5}, "minimum_group_size"),
        ({"minimum_score": None, "reviewer": None}, "minimum_score"),
