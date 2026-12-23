"""Everything that is special about images: reading, checking, writing and comparisons."""

import base64
import contextlib
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo
from torchvision.transforms.v2 import functional as transforms

from .config import ImageLimits
from .files import MARK, Inspection, SampleError, cached, read_content
from .files import find_similar as find_similar

NAME = "image"
# Descriptions of an image, for the report and the error analysis.
NUMBERS = ("width", "height", "aspect_ratio")
# How `similarity_vectors` are compared: the average difference of two colors, from 0 to 1.
DISTANCE = "manhattan"
# Transparent areas become white.
BACKGROUND = (255, 255, 255, 255)


{% include "data/image/reading.py" %}


def check(value: str | Path, limits: ImageLimits) -> Inspection:
    """Check and describe one image.

    Args:
        value: Full path.
        limits: Limits of this side.

    Returns:
        The description. The warning `resized` means that the model sees another size.
    """
    result = inspect(str(value), limits)
    size = result.description["height"], result.description["width"]
    if size != (limits.height, limits.width):
        result.warnings.append("resized")
    return result


def to_array(content: np.ndarray, limits: ImageLimits) -> np.ndarray:
    """Turn an image into the input or target of a network.

    Args:
        content: Result of `load`.
        limits: Limits of this side.

    Returns:
        Colors from -1 to 1.
    """
    return content.astype(np.float32) / 127.5 - 1


def load_array(value: str | Path, limits: ImageLimits) -> np.ndarray:
    """Read one image for the network.

    Args:
        value: Full path.
        limits: Limits of this side.

    Returns:
        Result of `to_array`.
    """
    return to_array(load(str(value), limits), limits)


def from_array(array: np.ndarray, limits: ImageLimits) -> np.ndarray:
    """Turn the output of a network into an image.

    Args:
        array: Colors around -1 to 1.
        limits: Limits of this side.

    Returns:
        Colors from 0 to 255, by channel, row and column.
    """
    return ((array + 1) * 127.5).round().clip(0, 255).astype(np.uint8)


def array_shape(limits: ImageLimits) -> tuple[int, int, int]:
    """Give the shape of `to_array`.

    Args:
        limits: Limits of this side.

    Returns:
        Channels, rows and columns.
    """
    return (3 if limits.color_mode == "RGB" else 1), limits.height, limits.width


def similarity_vectors(contents: list[np.ndarray], limits: ImageLimits) -> np.ndarray:
    """Turn images into rows that can be compared.

    Args:
        contents: Results of `load`, or generated images.
        limits: Limits of this side.

    Returns:
        One row for each image. Compare rows with `DISTANCE`.
    """
    rows = np.stack(contents).reshape(len(contents), -1).astype(np.float32)
    return rows / 255 / rows.shape[1]


def _picture(content: np.ndarray) -> Image.Image:
    return Image.fromarray(content[0] if len(content) == 1 else np.moveaxis(content, 0, -1))


def write(content: np.ndarray, path: Path, limits: ImageLimits, *, generated: bool) -> Path:
    """Write an image as PNG.

    Args:
        content: Colors from 0 to 255.
        path: Destination without a suffix.
        limits: Limits of this side.
        generated: Whether to mark the file as generated in its metadata.

    Returns:
        The file.
    """
    marks = PngInfo()
    if generated:
        marks.add_text("Comment", MARK)
    file = path.with_name(f"{path.name}.png")
    _picture(content).save(file, pnginfo=marks)
    return file


def is_marked(path: Path) -> bool:
    """Tell whether the metadata says that an image was generated.

    Args:
        path: Image file.

    Returns:
        Whether `write` marked it.
    """
    unreadable = (OSError, SyntaxError, ValueError)
    with contextlib.suppress(*unreadable), Image.open(path) as image:
        return MARK in str(image.info.get("Comment", ""))
    return False


def to_html(content: np.ndarray, limits: ImageLimits) -> str:
    """Show an image inside a page, without its name or metadata.

    Args:
        content: Colors from 0 to 255.
        limits: Limits of this side.

    Returns:
        An HTML element.
    """
    stream = io.BytesIO()
    _picture(content).save(stream, format="PNG")
    data = base64.b64encode(stream.getvalue()).decode()
    return f'<img alt="image" src="data:image/png;base64,{data}">'
