        ({"independence_confirmed_by": None}, "name a group_column"),
        ({"group_column": "machine"}, "must be group or time"),
        ({"split": {"strategy": "group", "column": "machine"}}, "needs a group_column"),
        (
            {"group_column": "machine", "split": {"strategy": "group", "column": "site"}},
            "must be the group_column",
        ),
        ({"id_columns": ["row_id"]}, "as in the manifest"),
        ({"usage_permission": ""}, "usage_permission"),
