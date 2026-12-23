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


{% include "data/audio/reading.py" %}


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


{% include "data/audio/inspect.py" %}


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
