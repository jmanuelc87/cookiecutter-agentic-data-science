class PreprocessingConfig(StrictModel):
    """How a recording becomes a spectrogram. Saved with the model and part of the cache key."""

    sample_rate: int = Field(default=16_000, ge=1_000)
    mono: Literal["average", "first_channel"] = "average"
    mel_bands: int = Field(default=40, ge=8)
    window: int = Field(default=512, ge=16)
    hop: int = Field(default=160, ge=1)
    clip_seconds: float = Field(default=1.0, gt=0)
    long_files: Literal["segments", "center"] = "segments"
    minimum_seconds: float = Field(default=0.1, gt=0)
    silence_level: float = Field(default=0.001, gt=0)
