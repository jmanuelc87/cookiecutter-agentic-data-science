class PretrainedConfig(StrictModel):
    """Which pretrained model to use, and how."""

    model_id: str | None = None
    revision: str | None = None
    mode: Literal["head", "fine_tune"] = "head"
    learning_rate: float = Field(default=0.00002, gt=0)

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


class ModelConfig(StrictModel):
    """Whether the network starts from random or from pretrained weights."""

    source: Literal["scratch", "pretrained"] = "scratch"
    pretrained: PretrainedConfig = PretrainedConfig()

    @model_validator(mode="after")
    def _pretrained_is_complete(self) -> Self:
        if self.source == "scratch":
            return self
        if not self.pretrained.model_id or not self.pretrained.revision:
            raise ValueError("source pretrained needs pretrained.model_id and pretrained.revision")
{% if cookiecutter.task in ["anomaly_detection", "clustering"] %}
        if self.pretrained.mode == "fine_tune":
            raise ValueError("fine_tune needs a target to learn from; this task has none, use head")
{% endif %}
        return self


class LoopConfig(StrictModel):
    """Settings of the training loop that do not change what the model can learn."""

    num_workers: int = Field(default=0, ge=0)
    mixed_precision: bool = True
    resume: bool = True


{% if cookiecutter.data_type == "image" %}
class AugmentationConfig(StrictModel):
    """Random changes of training images."""

    shift: float = Field(default=0.06, ge=0, lt=1)
    noise: float = Field(default=0.02, ge=0)
{% elif cookiecutter.data_type == "text" %}
class AugmentationConfig(StrictModel):
    """Random changes of training texts."""

    word_dropout: float = Field(default=0.1, ge=0, lt=1)
{% else %}
class AugmentationConfig(StrictModel):
    """Random changes of training recordings."""

    gain_db: float = Field(default=3.0, ge=0)
    noise_db: float = Field(default=1.0, ge=0)
{% endif %}
