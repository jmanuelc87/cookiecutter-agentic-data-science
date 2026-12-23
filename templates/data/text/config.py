class PreprocessingConfig(StrictModel):
    """How a text is cleaned. Saved with the model."""

    unicode_form: Literal["NFC", "NFKC"] = "NFC"
    collapse_whitespace: bool = True
    lowercase: bool = False
    maximum_characters: int = Field(default=2000, ge=1)
