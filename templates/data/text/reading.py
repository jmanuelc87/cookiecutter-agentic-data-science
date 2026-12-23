{% set Limits = "TextLimits" if cookiecutter.task == "r2r" else "PreprocessingConfig" %}
def read_text(value: str) -> str:
    """Read a text file.

    Args:
        value: Full path.

    Returns:
        Its content.
    """
    path = Path(value)
    if not path.is_file():
        raise SampleError("missing")
    try:
        return path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise SampleError("not_utf_8") from error


def clean(text: str, settings: {{ Limits }}) -> str:
    """Apply the few changes in the settings. Accents, case, numbers and punctuation stay.

    Args:
        text: Original text.
        settings: Preprocessing settings.

    Returns:
        The text that the model sees.
    """
    text = unicodedata.normalize(settings.unicode_form, text)
    if settings.collapse_whitespace:
        text = " ".join(text.split())
    if settings.lowercase:
        text = text.lower()
    return text[: settings.maximum_characters]
