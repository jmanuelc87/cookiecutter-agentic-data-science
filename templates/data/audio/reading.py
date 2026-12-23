def decode(content: bytes) -> tuple[np.ndarray, int]:
    """Decode a WAV, FLAC, OGG or MP3 file.

    Args:
        content: Content of the file.

    Returns:
        Samples from -1 to 1 by time and channel, and the original sample rate.
    """
    try:
        waveform, rate = soundfile.read(io.BytesIO(content), dtype="float32", always_2d=True)
    except (soundfile.SoundFileError, RuntimeError, ValueError) as error:
        raise SampleError("unreadable") from error
    if not len(waveform):
        raise SampleError("empty")
    if not np.isfinite(waveform).all():
        raise SampleError("unreadable")
    return waveform, int(rate)


def convert(waveform: np.ndarray, rate: int, *, mono: str, sample_rate: int) -> np.ndarray:
    """Convert a recording to one channel and one sample rate.

    Args:
        waveform: Samples by time and channel.
        rate: Original sample rate.
        mono: `average` of the channels, or `first_channel`.
        sample_rate: Wanted sample rate.

    Returns:
        Samples by time.
    """
    single = waveform.mean(axis=1) if mono == "average" else waveform[:, 0]
    signal = torch.from_numpy(np.ascontiguousarray(single, dtype=np.float32))
    return np.asarray(torchaudio.functional.resample(signal, rate, sample_rate).numpy())
