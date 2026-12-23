{% set Limits = "AudioLimits" if cookiecutter.task == "r2r" else "PreprocessingConfig" %}
def inspect(value: str, settings: {{ Limits }}) -> Inspection:
    """Check and describe one recording.

    For the fingerprint, the spectrogram is reduced to 33 bands and 16 periods, and each value is
    compared with the next band. Recordings are near-duplicates if at most `DIFFERENT_SHARE` of the
    512 comparisons differ. This finds copies in another format or volume, but not cuts.

    Args:
        value: Full path.
        settings: Preprocessing settings.

    Returns:
        The description.
    """
    content = read_content(value)
    waveform, rate = decode(content)
    duration = len(waveform) / rate
    loudness = float(np.sqrt((waveform**2).mean()))
    content_by_time = {{ "spectrogram(load(value, settings), settings)" if cookiecutter.task == "r2r" else "load(value, settings)" }}
    # Very short recordings have fewer periods, and the settings may ask for fewer bands.
    bands = min(content_by_time.shape[0], 33)
    periods = min(content_by_time.shape[1], 16)
    parts = np.array_split(content_by_time, periods, axis=1)
    coarse = np.array([[band.mean() for band in np.array_split(part, bands)] for part in parts])
    bits = (coarse[:, 1:] > coarse[:, :-1]).ravel()
    warnings = []
    if loudness < settings.silence_level:
        warnings.append("silent")
    if (np.abs(waveform) >= 0.999).mean() > CLIPPED_SHARE:
        warnings.append("clipped")
    if duration < settings.minimum_seconds:
        warnings.append("very_short")
    can_compare = "silent" not in warnings and periods == 16
    return Inspection(
        sha256=hashlib.sha256(content).hexdigest(),
        # Silent and very short recordings have nothing to compare.
        fingerprint=np.packbits(bits).tobytes().hex() if can_compare else "",
        description={
            "duration_seconds": round(duration, 3),
            "sample_rate": rate,
            "channels": waveform.shape[1],
            "loudness_db": round(20 * float(np.log10(max(loudness, 1e-6))), 1),
        },
        warnings=warnings,
    )
