RATE = 16_000


def tone(
    seconds: float, *, pitch: float = 440, volume: float = 0.5, rate: int = RATE
) -> np.ndarray:
    time = np.arange(int(seconds * rate)) / rate
    return volume * np.sin(2 * np.pi * pitch * time)


def write_audio(signal: np.ndarray, file: Path, rate: int = RATE) -> str:
    soundfile.write(file, signal, rate)
    return str(file)


@pytest.mark.parametrize("suffix", ["wav", "flac", "ogg", "mp3"])
def test_formats_channels_and_sample_rates_are_converted(
    suffix: str, tmp_path: Path, training_config: TrainingConfig
) -> None:
    settings = training_config.preprocessing
    expected = samples.load(write_audio(tone(1), tmp_path / "expected.wav"), settings)
    signal = tone(1, rate=44_100)
    file = write_audio(np.column_stack([signal, signal]), tmp_path / f"stereo.{suffix}", 44_100)
    description = samples.inspect(file, settings).description
    assert (description["channels"], description["sample_rate"]) == (2, 44_100)
    content = samples.load(file, settings)
    assert abs(content.shape[1] - expected.shape[1]) <= 15
    # The energy is in the same mel band as in the original.
    assert content.mean(axis=1).argmax() == expected.mean(axis=1).argmax()


def test_first_channel_can_be_used_alone() -> None:
    stereo = np.column_stack([np.ones(10), np.zeros(10)]).astype(np.float32)
    assert samples.convert(stereo, RATE, mono="average", sample_rate=RATE).tolist() == [0.5] * 10
    first = samples.convert(stereo, RATE, mono="first_channel", sample_rate=RATE)
    assert first.tolist() == [1] * 10


@pytest.mark.parametrize(
    ("signal", "warnings"),
    [
        (tone(1), []),
        (np.zeros(RATE), ["silent"]),
        (tone(1, volume=5).clip(-1, 1), ["clipped"]),
        (tone(0.02), ["very_short"]),
    ],
)
def test_problem_recordings_are_reported_and_still_work(
    signal: np.ndarray, warnings: list[str], tmp_path: Path, training_config: TrainingConfig
) -> None:
    settings = training_config.preprocessing
    file = write_audio(signal, tmp_path / "recording.wav")
    assert samples.inspect(file, settings).warnings == warnings
    content = samples.load(file, settings)
    assert content.shape[0] == settings.mel_bands and content.shape[1] >= 1
    assert np.isfinite(content).all()


def test_recordings_without_samples_are_rejected(
    tmp_path: Path, training_config: TrainingConfig
) -> None:
    file = write_audio(np.zeros(0), tmp_path / "empty.wav")
    with pytest.raises(samples.SampleError, match="empty"):
        samples.inspect(file, training_config.preprocessing)


def test_near_duplicates_are_copies_in_another_format_or_volume(
    tmp_path: Path, training_config: TrainingConfig
) -> None:
    settings = training_config.preprocessing
    signal = np.concatenate([tone(0.5, pitch=300), tone(0.5, pitch=2000)])
    signal += np.random.default_rng(0).normal(0, 0.05, len(signal))
    first = samples.inspect(write_audio(signal, tmp_path / "a.wav"), settings)
    second = samples.inspect(write_audio(signal * 0.5, tmp_path / "b.mp3"), settings)
    other = samples.inspect(write_audio(signal[::-1], tmp_path / "c.wav"), settings)
    fingerprints = pd.Series([item.fingerprint for item in (first, second, other)])
    assert samples.find_similar(fingerprints, fingerprints).tolist() == [2, 2, 1]
    assert first.sha256 != second.sha256
