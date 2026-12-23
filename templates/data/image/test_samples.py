def write_image(image: Image.Image, file: Path, **options: Any) -> str:
    image.save(file, **options)
    return str(file)


def test_rotated_photos_are_turned_upright_and_lose_their_metadata(
    tmp_path: Path, training_config: TrainingConfig
) -> None:
    settings = training_config.preprocessing
    pixels = np.zeros((20, 40, 3), dtype=np.uint8)
    pixels[:, :20] = 255
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    exif.get_ifd(ExifTags.IFD.GPSInfo)[ExifTags.GPS.GPSLatitudeRef] = "N"
    file = write_image(Image.fromarray(pixels), tmp_path / "photo.jpg", exif=exif)
    assert Image.open(file).getexif().get_ifd(ExifTags.IFD.GPSInfo)
    upright = samples.decode(samples.read_content(file), settings)
    assert upright.size == (20, 40)
    # The light half was on the left and is now on top.
    colors = np.asarray(upright)
    assert colors[:15].mean() > 240 and colors[25:].mean() < 15
    assert samples.inspect(file, settings).description["aspect_ratio"] == 0.5
    samples.write_example(file, tmp_path / "copy")
    assert not Image.open(tmp_path / "copy.png").getexif()


@pytest.mark.parametrize("mode", ["L", "LA", "RGBA", "P", "CMYK", "1", "I;16"])
def test_every_color_mode_is_converted(
    mode: str, tmp_path: Path, training_config: TrainingConfig
) -> None:
    pixels = np.tile(np.arange(0, 240, 6, dtype=np.uint8), (40, 1))
    image = Image.fromarray(pixels)
    if mode == "I;16":
        image = Image.fromarray(pixels.astype(np.uint16) * 257)
    else:
        image = image.convert("RGB").convert(mode)
    suffix = "tif" if mode == "CMYK" else "png"
    file = write_image(image, tmp_path / f"image.{suffix}")
    content = samples.load(file, training_config.preprocessing)
    settings = training_config.preprocessing
    assert content.shape == (len(settings.color_mode), settings.height, settings.width)
    assert content.dtype == np.uint8
    assert content[..., -4:].mean() > content[..., :4].mean() + 100


def test_transparent_areas_become_white(tmp_path: Path, training_config: TrainingConfig) -> None:
    file = write_image(Image.new("RGBA", (40, 40), (0, 0, 0, 0)), tmp_path / "image.png")
    assert (samples.load(file, training_config.preprocessing) == 255).all()


def test_very_large_images_are_rejected(tmp_path: Path, training_config: TrainingConfig) -> None:
    settings = training_config.preprocessing.model_copy(update={"maximum_pixels": 399})
    file = write_image(Image.new("RGB", (20, 20)), tmp_path / "image.png")
    with pytest.raises(samples.SampleError, match="too large"):
        samples.inspect(file, settings)


@pytest.mark.parametrize("fit", ["crop", "pad", "stretch"])
def test_other_shapes_are_fitted(fit: str, training_config: TrainingConfig) -> None:
    changes = {"fit": fit, "height": 16, "width": 16, "color_mode": "L"}
    settings = training_config.preprocessing.model_copy(update=changes)
    pixels = np.full((20, 60), 100, dtype=np.uint8)
    pixels[:, 20:40] = 200
    result = samples.preprocess(Image.fromarray(pixels), settings)[0]
    assert result.shape == (16, 16)
    border = {"crop": 200, "pad": 0, "stretch": 100}[fit]
    assert result[0, 0] == pytest.approx(border, abs=8)


def test_near_duplicates_are_copies_in_another_size_or_format(
    tmp_path: Path, training_config: TrainingConfig
) -> None:
    settings = training_config.preprocessing
    pixels = np.random.default_rng(0).integers(0, 255, (9, 9, 3), dtype=np.uint8)
    image = Image.fromarray(pixels).resize((90, 90), Image.Resampling.BICUBIC)
    first = samples.inspect(write_image(image, tmp_path / "a.png"), settings)
    smaller = image.resize((72, 72))
    second = samples.inspect(write_image(smaller, tmp_path / "b.jpg", quality=95), settings)
    other = samples.inspect(write_image(image.rotate(90), tmp_path / "c.png"), settings)
    fingerprints = pd.Series([item.fingerprint for item in (first, second, other)])
    assert samples.find_similar(fingerprints, fingerprints).tolist() == [2, 2, 1]
    assert first.sha256 != second.sha256
