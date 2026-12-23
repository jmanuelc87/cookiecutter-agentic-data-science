"""Everything that is special about images: reading, checking, preprocessing and synthetic data.

Nothing here knows the task. To support another kind of data, replace the functions of this module.
"""

import hashlib
import io
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.transforms.v2 import functional as transforms

from . import config
from .config import PreprocessingConfig

# Increase this number when the code below changes what `load` returns.
CACHE_VERSION = 1
SUFFIX = ".png"
# Descriptions of an image, and optional columns of the manifest, for the error analysis.
NUMBERS = ("width", "height", "aspect_ratio")
SEGMENTS = ("source",)
# Transparent areas become white.
BACKGROUND = (255, 255, 255, 255)
SMALL_SIDE = 8


{% include "data/media/contract.py" %}


def decode(content: bytes, settings: PreprocessingConfig) -> Image.Image:
    """Decode an image, turn it upright and convert it to the color mode in the settings.

    The result has no metadata, such as the place where a photo was taken.

    Args:
        content: Content of the file.
        settings: Preprocessing settings.

    Returns:
        The first frame of the image.
    """
    try:
        with Image.open(io.BytesIO(content)) as image:
            # The size is in the header, so a huge image is rejected before it needs memory.
            if image.width * image.height > settings.maximum_pixels:
                raise SampleError("too_large")
            image.load()
            upright = ImageOps.exif_transpose(image)
            if upright.mode.startswith("I;16"):
                upright = Image.fromarray((np.asarray(upright) // 257).astype(np.uint8))
            if upright.has_transparency_data:
                colors = upright.convert("RGBA")
                upright = Image.alpha_composite(Image.new("RGBA", colors.size, BACKGROUND), colors)
            converted = upright.convert(settings.color_mode)
    except SampleError:
        raise
    except Image.DecompressionBombError as error:
        raise SampleError("too_large") from error
    except (OSError, SyntaxError, ValueError, EOFError) as error:
        raise SampleError("unreadable") from error
    return Image.frombytes(converted.mode, converted.size, converted.tobytes())


def preprocess(image: Image.Image, settings: PreprocessingConfig) -> np.ndarray:
    """Give an image the size that the model needs.

    Args:
        image: Result of `decode`.
        settings: Preprocessing settings.

    Returns:
        Colors from 0 to 255, by channel, row and column.
    """
    size = [settings.height, settings.width]
    pixels = transforms.pil_to_tensor(image)
    if settings.fit == "stretch":
        return np.asarray(transforms.resize(pixels, size, antialias=True).numpy())
    scales = settings.height / image.height, settings.width / image.width
    scale = max(scales) if settings.fit == "crop" else min(scales)
    inner = [max(1, round(image.height * scale)), max(1, round(image.width * scale))]
    pixels = transforms.resize(pixels, inner, antialias=True)
    # Cuts off what is too large and adds black borders where something is missing.
    return np.asarray(transforms.center_crop(pixels, size).numpy())


def load(value: str, settings: PreprocessingConfig) -> np.ndarray:
    """Read and preprocess one image, or take the result from the cache.

    Args:
        value: Full path.
        settings: Preprocessing settings.

    Returns:
        Colors from 0 to 255, by channel, row and column.
    """
    content = read_content(value)
    return cached(
        content, settings.model_dump(), lambda: preprocess(decode(content, settings), settings)
    )


def inspect(value: str, settings: PreprocessingConfig) -> Inspection:
    """Check and describe one image.

    The fingerprint is a difference hash: the image is reduced to 9 x 8 gray pixels, and each pixel
    is compared with its right neighbor. Images are near-duplicates if at most
    `DIFFERENT_SHARE` of the 64 comparisons differ. This finds copies in another size or format, but not crops or
    rotations.

    Args:
        value: Full path.
        settings: Preprocessing settings.

    Returns:
        The description.
    """
    content = read_content(value)
    image = decode(content, settings)
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BOX), dtype=int)
    bits = (gray[:, 1:] > gray[:, :-1]).ravel()
    return Inspection(
        sha256=hashlib.sha256(content).hexdigest(),
        # An image without any edge, such as an empty page, has nothing to compare.
        fingerprint=np.packbits(bits).tobytes().hex() if bits.any() else "",
        description={
            "width": image.width,
            "height": image.height,
            "aspect_ratio": round(image.width / image.height, 3),
        },
        warnings=[] if gray.min() < gray.max() else ["one_color"],
    )


class SmallPixels(TransformerMixin, BaseEstimator):
    """Reduce images to a few pixels, as inputs for a simple baseline."""

    def fit(self, X: np.ndarray, y: Any = None) -> Self:  # noqa: N803
        """Do nothing, because there is nothing to learn.

        Args:
            X: Full paths.
            y: Not used.

        Returns:
            The fitted transformer.
        """
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        """Read and shrink the images.

        Args:
            X: Full paths.

        Returns:
            One row of colors for each image.
        """
        settings = PreprocessingConfig(height=SMALL_SIDE, width=SMALL_SIDE, maximum_pixels=2**40)
        return np.array([load(value, settings).ravel() for value in X[:, 0]], dtype=float) / 255


def simple_features(*, reduced: bool) -> Pipeline:
    """Create the inputs of the simple baselines.

    Args:
        reduced: Whether the model needs few values. Small images already have few.

    Returns:
        An unfitted transformer for the result of `SelectContent`.
    """
    return Pipeline([("pixels", SmallPixels()), ("scale", StandardScaler())])


def write_example(value: str, destination: Path) -> None:
    """Write one image for a person to look at, without its metadata.

    Args:
        value: Full path.
        destination: File name without suffix.
    """
    decode(read_content(value), PreprocessingConfig()).save(destination.with_suffix(SUFFIX))


def number_of(traits: Traits) -> float:
    """Tell the number that a synthetic image shows: the diameter of its shape.

    Args:
        traits: Traits of the sample.

    Returns:
        Diameter in pixels.
    """
    return round(8 + 14 * traits.amount, 1)


def make_sample(traits: Traits, rng: np.random.Generator) -> bytes:
    """Draw one synthetic image of 32 x 32 pixels: a circle or a square, with noise.

    Args:
        traits: The label decides the shape, the amount its size and the kind its color.
{% if cookiecutter.task == "anomaly_detection" %}
            An unusual image has two bright stripes across it.
{% endif %}
        rng: Random generator.

    Returns:
        Content of a PNG file.
    """
    rows, columns = np.mgrid[0:32, 0:32]
    top, left = 15.5 + rng.uniform(-4, 4, size=2)
    radius = number_of(traits) / 2
    if traits.label is None or traits.label:
        shape = (rows - top) ** 2 + (columns - left) ** 2 <= radius**2
    else:
        # The same area as the circle, so that brightness does not reveal the shape.
        side = radius * np.sqrt(np.pi) / 2
        shape = np.maximum(abs(rows - top), abs(columns - left)) <= side
    palette = [(60, 110, 200), (210, 70, 60), (70, 170, 90), (225, 190, 60)]
    colors = np.full((32, 32, 3), 40.0)
    colors[shape] = palette[traits.kind or 0]
{% if cookiecutter.task == "anomaly_detection" %}
    if traits.unusual:
        start = rng.integers(2, 12)
        colors[(rows + columns - start) % 22 < 3] = (240, 240, 240)
{% endif %}
    colors += rng.normal(0, 8, size=colors.shape)
    stream = io.BytesIO()
    Image.fromarray(colors.clip(0, 255).astype(np.uint8)).save(stream, "PNG")
    return stream.getvalue()
