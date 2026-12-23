{% set resources = [cookiecutter.input_resource, cookiecutter.output_resource] %}
{% set input, output = resources %}
{% set pair = cookiecutter.__r2r_pair %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
{% if "text" in resources %}
class TextLimits(StrictModel):
    """How a text is cleaned, and how long it can be."""

    unicode_form: Literal["NFC", "NFKC"] = "NFC"
    collapse_whitespace: bool = True
    lowercase: bool = False
    maximum_characters: int = Field(ge=1, le=2000)


{% endif %}
{% if "image" in resources %}
class ImageLimits(StrictModel):
    """Size and colors of an image. The network halves the size twice, so it must divide by 4."""

    color_mode: Literal["RGB", "L"] = "RGB"
    height: int = Field(ge=16, le=512, multiple_of=4)
    width: int = Field(ge=16, le=512, multiple_of=4)
    fit: Literal["crop", "pad", "stretch"] = "pad"
    maximum_pixels: int = Field(default=50_000_000, ge=1)


{% endif %}
{% if "audio" in resources %}
class AudioLimits(StrictModel):
    """Length of a sound, and the spectrogram that the network sees."""

    seconds: float = Field(gt=0, le=30)
    sample_rate: int = Field(default=16_000, ge=1_000)
    mono: Literal["average", "first_channel"] = "average"
    mel_bands: int = Field(default=32, ge=16, le=128, multiple_of=4)
    window: int = Field(default=1024, ge=64)
    hop: int = Field(default=512, ge=16)
    minimum_seconds: float = Field(default=0.1, gt=0)
    silence_level: float = Field(default=0.001, gt=0)

    @property
    def samples(self) -> int:
        """Number of samples in every sound."""
        return round(self.seconds * self.sample_rate)

    @property
    def frames(self) -> int:
        """Number of spectrogram columns. The network halves it twice, so it divides by 4."""
        return -(-(self.samples // self.hop + 1) // 4) * 4


{% endif %}
class PreprocessingConfig(StrictModel):
    """Limits for both sides. Saved with the model and part of the cache key."""

    input: {{ input | capitalize }}Limits
    output: {{ output | capitalize }}Limits


{% if pretrained %}
class PretrainedConfig(StrictModel):
    """Which pretrained model to use, and how."""

    model_id: str | None = None
    revision: str | None = None
{% if pair == "A2T" %}
    # full changes the whole model, lora only a small adapter.
    mode: Literal["lora", "full"] = "lora"
{% endif %}
    rank: int = Field(default=8, ge=1)
{% if pair in ["T2T", "I2T"] %}
    prompt: str = ""
{% endif %}
{% if pair == "A2T" %}
    language: str | None = None
{% endif %}

{% include "data/media/config_model_id.py" %}


{% endif %}
class ModelConfig(StrictModel):
    """Size of the network{% if pretrained %}, or the pretrained model that replaces it{% endif %}."""

{% if pretrained %}
    source: Literal["scratch", "pretrained"] = "scratch"
{% else %}
    source: Literal["scratch"] = "scratch"
{% endif %}
    width: int = Field(default=96, ge=32, multiple_of=8)
    heads: int = Field(default=4, ge=1)
    encoder_layers: int = Field(default=2, ge=1)
    decoder_layers: int = Field(default=2, ge=1)
{% if cookiecutter.output_resource != "text" %}
    matching_weight: float = Field(default=0.3, ge=0)
{% endif %}
{% if pair in ["I2I", "A2A"] %}
    aligned_pairs: bool = False
{% endif %}
{% if pretrained %}
    pretrained: PretrainedConfig = PretrainedConfig()
{% endif %}

{% if not pretrained %}
    @field_validator("source", mode="before")
    @classmethod
    def _only_scratch(cls, value: str) -> str:
        if value == "pretrained":
            raise ValueError(
                "pretrained is not available for {{ pair }}. CUSTOMIZE.md explains how to add it"
            )
        return value

{% endif %}
    @model_validator(mode="after")
    def _is_complete(self) -> Self:
        if self.width % self.heads:
            raise ValueError("width must be a multiple of heads")
{% if pretrained %}
        chosen = self.pretrained.model_id and self.pretrained.revision
        if self.source == "pretrained" and not chosen:
            raise ValueError("source pretrained needs pretrained.model_id and pretrained.revision")
{% endif %}
        return self


class LoopConfig(StrictModel):
    """Settings of the training loop."""

    steps: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    batch_size: int = Field(ge=1)
    gradient_accumulation: int = Field(default=1, ge=1)
    # mixed uses fewer bits where possible, on CUDA only.
    precision: Literal["mixed", "full"] = "mixed"
    checkpoint_interval: int = Field(ge=1)
    validation_samples: int = Field(default=48, ge=2)
    resume: bool = True


class GenerationConfig(StrictModel):
    """How outputs are created. Saved with the model."""

    seed: int = Field(default=0, ge=0)
    batch_size: int = Field(default=32, ge=1)
{% if cookiecutter.output_resource == "text" %}
    # 0 always takes the most likely next byte. Higher values are more random.
    temperature: float = Field(default=0.0, ge=0)
{% else %}
    steps: int = Field(default=16, ge=1)
    guidance: float = Field(default=2.0, ge=1)
{% endif %}


class TrainingConfig(StrictModel):
    """Contents of `configs/training.yaml`."""

    seed: int = Field(ge=0)
    data: DataConfig
    preprocessing: PreprocessingConfig
    model: ModelConfig
    training: LoopConfig
    generation: GenerationConfig
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    register_candidate: bool = True
{% if pair in ["I2I", "A2A"] %}

    @model_validator(mode="after")
    def _aligned_sides_are_equal(self) -> Self:
        if self.model.aligned_pairs and self.preprocessing.input != self.preprocessing.output:
            raise ValueError("model.aligned_pairs needs the same preprocessing for both sides")
        return self
{% endif %}


class EvaluationConfig(StrictModel):
    """Contents of `configs/evaluation.yaml`, which is protected."""

    split_seed: int = Field(ge=0)
    test_size: float = Field(gt=0, lt=0.5)
    validation_size: float = Field(gt=0, lt=0.5)
    samples: int = Field(ge=2)
    seed: int = Field(ge=0)
    copying_limit: float = Field(ge=0)
    review_samples: int = Field(ge=1)
