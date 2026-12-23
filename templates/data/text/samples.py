"""Everything that is special about texts: reading, checking, cleaning and synthetic data.

Nothing here knows the task. To support another kind of data, replace the functions of this module.
"""

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer{% if cookiecutter.task == "clustering" %}, Normalizer{% endif %}


from .config import PreprocessingConfig

# Descriptions of a text, and optional columns of the manifest, for the error analysis.
NUMBERS = ("characters", "words")
SEGMENTS = ("language",)
# Words, and every other visible character on its own, such as punctuation and emoji.
TOKEN = r"\w+|[^\w\s]"
{% if cookiecutter.framework == "pytorch" %}
TOKEN_PATTERN = re.compile(TOKEN)
{% endif %}
# Enough for the short demo texts. Real texts usually need more, for example 50 to 200.
COMPONENTS = 5


{% include "data/media/contract.py" %}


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


def clean(text: str, settings: PreprocessingConfig) -> str:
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


def load_texts(frame: pd.DataFrame, settings: PreprocessingConfig) -> list[str]:
    """Clean the texts of the manifest, reading them from files if it has paths.

    Args:
        frame: Manifest rows.
        settings: Preprocessing settings.

    Returns:
        One text for each row.
    """
    column = content_column(frame)
    return [
        clean(value if column == "text" else read_text(value), settings) for value in frame[column]
    ]


def inspect(value: str, settings: PreprocessingConfig, *, from_file: bool = False) -> Inspection:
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


def first_column(rows: np.ndarray) -> np.ndarray:
    """Turn one column of texts into a list of texts, as `TfidfVectorizer` needs.

    Args:
        rows: One row and one column for each text.

    Returns:
        The texts.
    """
    return np.asarray(rows[:, 0])


def simple_features(*, reduced: bool) -> Pipeline:
    """Create TF-IDF features. The vocabulary must be fitted on training data only.

    Args:
        reduced: Whether the model needs few values. Then the features are reduced to
            `COMPONENTS` values with a singular value decomposition.

    Returns:
        An unfitted transformer for the result of `SelectContent`.
    """
    steps: list[tuple[str, Any]] = [
        ("texts", FunctionTransformer(first_column)),
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=False,
                token_pattern=TOKEN,
                min_df=2,
                max_features=20_000,
                sublinear_tf=True,
            ),
        ),
    ]
    if reduced:
        steps.append(("reduce", TruncatedSVD(COMPONENTS, random_state=0)))
{% if cookiecutter.task == "clustering" %}
        steps.append(("scale", Normalizer()))
{% endif %}
    return Pipeline(steps)


def write_example(value: str, destination: Path) -> None:
    """Write one text for a person to look at.

    Args:
        value: Cleaned text.
        destination: File name without suffix.
    """
    destination.with_suffix(".txt").write_text(value + "\n", encoding="utf-8")


def number_of(traits: Traits) -> float:
    """Tell the number that a synthetic text expresses: a rating.

    Args:
        traits: Traits of the sample.

    Returns:
        Rating from 0 to 10.
    """
    return round(10 * traits.amount, 1)


# Subjects of the four natural groups, and opinions from bad to good.
SUBJECTS = {
    "en": [
        ["the soup", "the bread", "the kitchen", "the waiter", "the dessert"],
        ["the engine", "the brakes", "the tyres", "the garage", "the mechanic"],
        ["the guitar", "the singer", "the concert", "the melody", "the stage"],
        ["the router", "the keyboard", "the screen", "the laptop", "the printer"],
    ],
    "es": [
        ["la sopa", "el pan", "la cocina", "el camarero", "el postre"],
        ["el motor", "los frenos", "las ruedas", "el taller", "la mecánica"],
        ["la guitarra", "la canción", "el concierto", "la melodía", "el escenario"],
        ["la conexión", "el teclado", "la pantalla", "el portátil", "la impresora"],
    ],
}
OPINIONS = {
    "en": ["awful 😡", "poor", "acceptable", "good", "excellent 😀"],
    "es": ["pésimo 😡", "malo", "aceptable", "bueno", "magnífico 😀"],
}
PATTERNS = {
    "en": "{day}, {city}, visit {number}: {subjects} — {opinions}!",
    "es": "{day}, {city}, visita {number}: {subjects} — ¡{opinions}!",
}
DAYS = {
    "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
    "es": ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes"],
}
CITIES = ["Accra", "Bogotá", "Kyoto", "Lima", "Lisboa", "Oslo", "Quito", "Torino"]
{% if cookiecutter.task == "anomaly_detection" %}
STRANGE = ["segfault", "0xDEAD", "stacktrace", "NullPointer", "kernel", "overflow", "malloc"]
{% endif %}


def make_sample(traits: Traits, language: str, rng: np.random.Generator) -> str:
    """Write one synthetic text: an opinion about two things in Spanish or English.

    Args:
        traits: The label decides whether the opinions are good or bad, and without a label the
            amount decides it. The kind decides the topic, and then all opinions are the same.
{% if cookiecutter.task == "anomaly_detection" %}
            An unusual text is a computer error.
{% endif %}
        language: `es` or `en`.
        rng: Random generator.

    Returns:
        A short text that no other sample has.
    """
    number = f"{traits.position:05d}"
{% if cookiecutter.task == "anomaly_detection" %}
    if traits.unusual:
        return f"Error {number}: " + " ".join(rng.choice(STRANGE, size=5))
{% endif %}
    if traits.kind is not None:
        subjects = rng.choice(SUBJECTS[language][traits.kind], size=4, replace=False)
        levels = [2]
    else:
        subjects = rng.choice(SUBJECTS[language][rng.integers(4)], size=2, replace=False)
        amount = traits.amount
        if traits.label is not None:
            amount = rng.uniform(0.6, 1) if traits.label else rng.uniform(0, 0.4)
        # Opinions between two levels use some words of each, so their average gives the amount.
        level = amount * (len(OPINIONS[language]) - 1)
        levels = [int(level) + int(rng.random() < level % 1) for _ in range(4)]
    return PATTERNS[language].format(
        day=rng.choice(DAYS[language]),
        city=rng.choice(CITIES),
        number=number,
        subjects=", ".join(subjects),
        opinions=", ".join(OPINIONS[language][i] for i in levels),
    )
