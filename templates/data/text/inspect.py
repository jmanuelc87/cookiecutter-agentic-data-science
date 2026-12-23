{% set Limits = "TextLimits" if cookiecutter.task == "r2r" else "PreprocessingConfig" %}
def inspect(value: str, settings: {{ Limits }}, *, from_file: bool = False) -> Inspection:
    """Check and describe one text.

    Two texts are near-duplicates if they have the same words and numbers. Case, accents,
    punctuation, order and repetitions do not matter. This does not find paraphrases.

    Args:
        value: The text, or the full path of a text file.
        settings: Preprocessing settings.
        from_file: Whether `value` is a path.

    Returns:
        The description.
    """
    text = read_text(value) if from_file else value
    if not text.strip():
        raise SampleError("empty")
    whole = clean(text, settings.model_copy(update={"maximum_characters": len(text) * 4 + 1}))
    plain = unicodedata.normalize("NFKD", text.casefold())
    words = set(re.findall(r"\w+", "".join(c for c in plain if not unicodedata.combining(c))))
    digest = hashlib.sha256(unicodedata.normalize("NFC", text.strip()).encode()).hexdigest()
    joined = " ".join(sorted(words)).encode()
    return Inspection(
        sha256=digest,
        fingerprint=hashlib.sha256(joined).hexdigest()[:16] if words else "",
        description={"characters": len(whole), "words": len(whole.split())},
        warnings=["cut_off"] if len(whole) > settings.maximum_characters else [],
    )
