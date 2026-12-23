"""Everything that is special about texts: reading, checking, bytes and comparisons."""

import hashlib
import html
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from .config import TextLimits
from .files import Inspection, SampleError

NAME = "text"
# Descriptions of a text, for the report and the error analysis.
NUMBERS = ("characters", "words")
# How `similarity_vectors` are compared.
DISTANCE = "cosine"

# Every byte is one symbol, so any language works. These three are added to the 256 bytes.
PADDING, START, END = 256, 257, 258
SYMBOLS = 259


{% include "data/text/reading.py" %}


{% include "data/text/inspect.py" %}


{% include "data/media/near_duplicates_text.py" %}


def check(value: str | Path, limits: TextLimits) -> Inspection:
    """Check and describe one text.

    Args:
        value: The text, or the full path of a text file.
        limits: Limits of this side.

    Returns:
        The description.
    """
    return inspect(str(value), limits, from_file=isinstance(value, Path))


def load(value: str | Path, limits: TextLimits) -> str:
    """Read and clean one text, and cut it off at the limit.

    Args:
        value: The text, or the full path of a text file.
        limits: Limits of this side.

    Returns:
        The text that the model sees.
    """
    return clean(read_text(str(value)) if isinstance(value, Path) else value, limits)


def to_array(content: str, limits: TextLimits) -> np.ndarray:
    """Turn a text into symbols.

    Args:
        content: Result of `load`.
        limits: Limits of this side.

    Returns:
        A start symbol, the bytes and an end symbol.
    """
    return np.array([START, *content.encode("utf-8"), END], dtype=np.int64)


def load_array(value: str | Path, limits: TextLimits) -> np.ndarray:
    """Read one text and turn it into symbols.

    Args:
        value: The text, or the full path of a text file.
        limits: Limits of this side.

    Returns:
        Result of `to_array`.
    """
    return to_array(load(value, limits), limits)


def from_array(array: np.ndarray, limits: TextLimits) -> str:
    """Turn symbols back into a text. Bytes that are not valid UTF-8 become a replacement sign.

    Args:
        array: Symbols, with or without the added ones.
        limits: Limits of this side.

    Returns:
        The text.
    """
    text = bytes(int(symbol) for symbol in array if symbol < PADDING).decode("utf-8", "replace")
    return text[: limits.maximum_characters]


@lru_cache(maxsize=1)
def _vectorizer() -> HashingVectorizer:
    return HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=2**12)


def similarity_vectors(contents: list[str], limits: TextLimits) -> np.ndarray:
    """Count parts of words, to find similar texts.

    Args:
        contents: Results of `load`, or generated texts.
        limits: Limits of this side.

    Returns:
        One row for each text. Compare rows with `DISTANCE`.
    """
    return np.asarray(_vectorizer().transform(contents).toarray(), dtype=np.float32)


def to_html(content: str, limits: TextLimits) -> str:
    """Show a text inside a page.

    Args:
        content: The text.
        limits: Limits of this side.

    Returns:
        An HTML element.
    """
    return f"<blockquote>{html.escape(content)}</blockquote>"
