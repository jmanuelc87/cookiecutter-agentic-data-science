{% set Limits = "ImageLimits" if cookiecutter.task == "r2r" else "PreprocessingConfig" %}
def decode(content: bytes, settings: {{ Limits }}) -> Image.Image:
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


def preprocess(image: Image.Image, settings: {{ Limits }}) -> np.ndarray:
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


def load(value: str, settings: {{ Limits }}) -> np.ndarray:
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


def inspect(value: str, settings: {{ Limits }}) -> Inspection:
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
