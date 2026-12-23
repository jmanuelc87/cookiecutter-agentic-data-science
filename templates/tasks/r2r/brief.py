{% set pair = cookiecutter.__r2r_pair %}
{% set can_align = pair in ["I2I", "A2A"] %}
class SideBrief(StrictModel):
    """Where the inputs or the outputs come from. Both sides need their own permission."""

    source: str = Field(min_length=1)
    license: str = Field(min_length=1)
    permission: str = Field(min_length=1)


class PeopleBrief(StrictModel):
    """Whether voices, faces or writing of real people appear, and what they agreed to."""

    appear: bool
    consent_confirmed: bool
    consent_document: str | None


class Brief(StrictModel):
    """Facts about the project that code cannot infer."""

    status: Literal["demo", "ready"]
    purpose: str = Field(min_length=1)
    good_output: str = Field(min_length=1)
    pairs_aligned: bool
    several_good_outputs: bool
    inputs: SideBrief
    outputs: SideBrief
    people: PeopleBrief
    output_use: str = Field(min_length=1)
    disclosure: str = Field(min_length=1)
    generated_training_data_allowed: bool
    primary_metric: Metric
    minimum_score: float
    reviewer: str = Field(min_length=1)
    acceptance_rule: str = Field(min_length=1)
    group_column: str | None
    independence_confirmed_by: str | None
    split: SplitBrief
    data_sensitivity: Literal["synthetic", "public", "internal", "confidential", "restricted"]
    external_services: ExternalServices
    other_constraints: list[str]

    @model_validator(mode="after")
    def _metric_fits_the_pairs(self) -> Self:
{% if can_align %}
        if self.primary_metric in ALIGNED_METRICS and not self.pairs_aligned:
            raise ValueError(f"primary_metric {self.primary_metric} needs pairs_aligned: true")
{% else %}
        if self.pairs_aligned:
            raise ValueError("pairs_aligned is only possible for image to image and audio to audio")
{% endif %}
{% if cookiecutter.output_resource == "text" %}
        if self.primary_metric == "exact_match" and self.several_good_outputs:
            raise ValueError("primary_metric exact_match needs several_good_outputs: false")
{% endif %}
        return self

    @model_validator(mode="after")
    def _related_pairs_stay_together(self) -> Self:
        if self.group_column is None:
            if not (self.independence_confirmed_by or "").strip():
                raise ValueError(
                    "name a group_column, or the person who confirmed that the pairs are "
                    "independent in independence_confirmed_by"
                )
            if self.split.strategy == "group":
                raise ValueError("split.strategy group needs a group_column")
        elif self.split.strategy == "random":
            raise ValueError("with a group_column, split.strategy must be group or time")
        elif self.split.strategy == "group" and self.split.column != self.group_column:
            raise ValueError("split.column must be the group_column when split.strategy is group")
        return self

    @model_validator(mode="after")
    def _ready_is_real(self) -> Self:
        if self.status != "ready":
            return self
        if leftovers := find_demo_values(self.model_dump()):
            raise ValueError(f"status is ready but demo values remain in: {leftovers}")
        if self.primary_metric == "concept_accuracy":
            raise ValueError("primary_metric concept_accuracy only works with the demo data")
        documented = bool((self.people.consent_document or "").strip())
        if self.people.appear and not (self.people.consent_confirmed and documented):
            raise ValueError(
                "real people appear in the data, so people.consent_confirmed must be true and "
                "people.consent_document must say where their consent is documented. It must cover "
                "training a model that can imitate them"
            )
        return self
