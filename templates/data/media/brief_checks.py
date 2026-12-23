    @model_validator(mode="after")
    def _similar_samples_stay_together(self) -> Self:
        if self.group_column is None:
            if not (self.independence_confirmed_by or "").strip():
                raise ValueError(
                    "name a group_column, or the person who confirmed that the samples are "
                    "independent in independence_confirmed_by"
                )
            if self.split.strategy == "group":
                raise ValueError("split.strategy group needs a group_column")
        elif self.split.strategy == "random":
            raise ValueError("with a group_column, split.strategy must be group or time")
        elif self.split.strategy == "group" and self.split.column != self.group_column:
            raise ValueError("split.column must be the group_column when split.strategy is group")
        if self.id_columns != ["sample_id"]:
            raise ValueError("id_columns must be [sample_id], as in the manifest")
        return self
