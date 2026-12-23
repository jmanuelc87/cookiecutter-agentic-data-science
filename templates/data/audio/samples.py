"""Everything that is special about audio: reading, checking, spectrograms and synthetic data.

Nothing here knows the task. To support another kind of data, replace the functions of this module.
"""

import hashlib
import io
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import soundfile
import torch
import torchaudio
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .config import PreprocessingConfig

# Increase this number when the code below changes what `load` returns.
CACHE_VERSION = 1
SUFFIX = ".wav"
# Descriptions of a recording, and optional columns of the manifest, for the error analysis.
NUMBERS = ("duration_seconds", "sample_rate", "channels", "loudness_db")
SEGMENTS = ("source",)
# Share of samples at the limit from which a recording counts as clipped.
CLIPPED_SHARE = 0.001
# Energy of digital silence in decibels, the lowest value in a spectrogram.
SILENCE = -100.0


{% include "data/media/contract.py" %}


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


@lru_cache(maxsize=4)
def _mel_transform(sample_rate: int, window: int, hop: int, bands: int) -> torch.nn.Module:
    transform: torch.nn.Module = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, n_fft=window, hop_length=hop, n_mels=bands, center=False
    )
    return transform


def spectrogram(signal: np.ndarray, settings: PreprocessingConfig) -> np.ndarray:
    """Compute the log-mel spectrogram of a whole recording.

    Args:
        signal: Result of `convert`.
        settings: Preprocessing settings.

    Returns:
        Energy in decibels by mel band and time. Recordings shorter than one window are filled
        with silence.
    """
    padded = np.pad(signal, (0, max(0, settings.window - len(signal))))
    transform = _mel_transform(
        settings.sample_rate, settings.window, settings.hop, settings.mel_bands
    )
    with torch.no_grad():
        energy: torch.Tensor = transform(torch.from_numpy(padded))
    return np.asarray(10 * torch.log10(energy.clamp(min=10 ** (SILENCE / 10))).numpy())


def load_signal(value: str, sample_rate: int, mono: str) -> np.ndarray:
    """Read one recording and convert it, without the cache.

    Args:
        value: Full path.
        sample_rate: Wanted sample rate.
        mono: `average` or `first_channel`.

    Returns:
        Samples by time.
    """
    waveform, rate = decode(read_content(value))
    return convert(waveform, rate, mono=mono, sample_rate=sample_rate)


def load(value: str, settings: PreprocessingConfig) -> np.ndarray:
    """Compute the spectrogram of one recording, or take it from the cache.

    Args:
        value: Full path.
        settings: Preprocessing settings.

    Returns:
        Energy in decibels by mel band and time, for the whole recording.
    """
    content = read_content(value)

    def compute() -> np.ndarray:
        waveform, rate = decode(content)
        signal = convert(waveform, rate, mono=settings.mono, sample_rate=settings.sample_rate)
        return spectrogram(signal, settings)

    return cached(content, settings.model_dump(), compute)


def inspect(value: str, settings: PreprocessingConfig) -> Inspection:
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
    content_by_time = load(value, settings)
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


class AverageEnergies(TransformerMixin, BaseEstimator):
    """Average the energy of each mel band over time, as inputs for a simple baseline."""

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
        """Read the recordings and compute the averages.

        Args:
            X: Full paths.

        Returns:
            One row for each recording and one column for each mel band.
        """
        settings = PreprocessingConfig()
        return np.array([load(value, settings).mean(axis=1) for value in X[:, 0]], dtype=float)


def simple_features(*, reduced: bool) -> Pipeline:
    """Create the inputs of the simple baselines.

    Args:
        reduced: Whether the model needs few values. There is one per mel band in any case.

    Returns:
        An unfitted transformer for the result of `SelectContent`.
    """
    return Pipeline([("energies", AverageEnergies()), ("scale", StandardScaler())])


def write_example(value: str, destination: Path) -> None:
    """Write one recording for a person to listen to, without its metadata.

    Args:
        value: Full path.
        destination: File name without suffix.
    """
    waveform, rate = decode(read_content(value))
    soundfile.write(destination.with_suffix(SUFFIX), waveform, rate)


def number_of(traits: Traits) -> float:
    """Tell the number that a synthetic recording contains: the pitch of its tone.

    Args:
        traits: Traits of the sample.

    Returns:
        Pitch in hertz.
    """
    return round(250 + 1500 * traits.amount, 1)


def make_sample(traits: Traits, rng: np.random.Generator) -> bytes:
    """Create one synthetic recording: a tone of one second, with noise.

    Args:
        traits: The label decides between a pure tone and one with overtones, and the amount the
            pitch. The kind decides between low and high, and between steady and pulsing.
{% if cookiecutter.task == "anomaly_detection" %}
            An unusual recording has two loud bursts of noise.
{% endif %}
        rng: Random generator.

    Returns:
        Content of a WAV file.
    """
    rate = 16_000
    time = np.arange(rate) / rate
    pitch = number_of(traits)
    if traits.kind is not None:
        pitch = (400 if traits.kind % 2 else 1600) + 100 * traits.amount
    angle = 2 * np.pi * pitch * time + rng.uniform(0, 2 * np.pi)
    signal = np.sin(angle)
    if traits.label:
        signal = (signal + np.sin(3 * angle) / 2 + np.sin(5 * angle) / 3) / 1.5
    if traits.kind is not None and traits.kind >= 2:
        signal = signal * (np.sin(2 * np.pi * 4 * time) > 0)
    signal = rng.uniform(0.2, 0.4) * signal + rng.normal(0, 0.01, size=rate)
{% if cookiecutter.task == "anomaly_detection" %}
    if traits.unusual:
        for start in rng.uniform(0, 0.8, size=2):
            chosen = (time >= start) & (time < start + 0.15)
            signal[chosen] += rng.normal(0, 0.25, size=int(chosen.sum()))
{% endif %}
    stream = io.BytesIO()
    soundfile.write(stream, signal.clip(-0.99, 0.99), rate, format="WAV", subtype="PCM_16")
    return stream.getvalue()
