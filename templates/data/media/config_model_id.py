    @field_validator("revision")
    @classmethod
    def _full_commit_hash(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[0-9a-f]{40}", value):
            raise ValueError("must be a full commit hash with 40 characters, not a name like main")
        return value

    @field_validator("model_id")
    @classmethod
    def _repository_name(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[\w-][\w.-]*(/[\w-][\w.-]*)?", value):
            raise ValueError("must be a Hugging Face model ID, such as organization/name")
        return value
