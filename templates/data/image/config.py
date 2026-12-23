class PreprocessingConfig(StrictModel):
    """How an image becomes an array. Saved with the model and part of the cache key."""

    color_mode: Literal["RGB", "L"] = "RGB"
    height: int = Field(default=32, ge=8)
    width: int = Field(default=32, ge=8)
    fit: Literal["crop", "pad", "stretch"] = "crop"
    maximum_pixels: int = Field(default=50_000_000, ge=1)
