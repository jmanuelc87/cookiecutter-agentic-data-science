"""Everything that is special about audio: reading, checking, spectrograms, writing and comparisons."""

import base64
import contextlib
import hashlib
import io
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile
import torch
import torchaudio

from .config import AudioLimits
from .files import MARK, Inspection, SampleError, cached, read_content
from .files import find_similar as find_similar

NAME = "audio"
# Descriptions of a sound, for the report and the error analysis.
NUMBERS = ("duration_seconds", "sample_rate", "channels", "loudness_db")
# How `similarity_vectors` are compared: the average difference in decibels.
DISTANCE = "manhattan"
# Share of samples at the limit from which a sound counts as clipped.
CLIPPED_SHARE = 0.001
# Quiet parts of the spectrogram are raised to this level, in decibels.
QUIET = -20.0
# The network sees (decibels - MIDDLE) / SCALE, which is roughly between -1 and 2.
MIDDLE, SCALE = 5.0, 20.0


{% include "data/audio/reading.py" %}


@lru_cache(maxsize=4)
def _mel_transform(limits: AudioLimits) -> torch.nn.Module:
    transform: torch.nn.Module = torchaudio.transforms.MelSpectrogram(
        sample_rate=limits.sample_rate,
        n_fft=limits.window,
        hop_length=limits.hop,
        n_mels=limits.mel_bands,
    )
    return transform


@lru_cache(maxsize=4)
def _sound_transform(limits: AudioLimits) -> torch.nn.Module:
    transform: torch.nn.Module = torch.nn.Sequential(
        torchaudio.transforms.InverseMelScale(
            n_stft=limits.window // 2 + 1,
            n_mels=limits.mel_bands,
            sample_rate=limits.sample_rate,
            driver="gelsd",
        ),
        # Without a random start, the same spectrogram always gives the same sound.
        torchaudio.transforms.GriffinLim(
            n_fft=limits.window, hop_length=limits.hop, rand_init=False
        ),
    )
    return transform


def spectrogram(content: np.ndarray, limits: AudioLimits) -> np.ndarray:
    """Compute the log-mel spectrogram of a sound.

    Args:
        content: Result of `load`, or a generated sound.
        limits: Limits of this side.

    Returns:
        Energy in decibels by mel band and time.
    """
    signal = torch.from_numpy(np.ascontiguousarray(content, dtype=np.float32))
    with torch.no_grad():
        energy: torch.Tensor = _mel_transform(limits)(signal)
    decibels = (10 * torch.log10(energy.clamp(min=1e-10))).clamp(min=QUIET).numpy()
    missing = limits.frames - decibels.shape[1]
    return np.pad(decibels, ((0, 0), (0, max(0, missing))), constant_values=QUIET)


def load(value: str | Path, limits: AudioLimits) -> np.ndarray:
    """Read one sound, or take it from the cache. Its length is always `limits.seconds`.

    Args:
        value: Full path.
        limits: Limits of this side.

    Returns:
        Samples from -1 to 1 by time. The end of a long sound is cut off, and silence is added to
        a short one.
    """
    content = read_content(str(value))

    def compute() -> np.ndarray:
        waveform, rate = decode(content)
        signal = convert(waveform, rate, mono=limits.mono, sample_rate=limits.sample_rate)
        signal = signal[: limits.samples]
        return np.pad(signal, (0, limits.samples - len(signal)))

    return cached(content, {"sound": limits.model_dump()}, compute)


def to_array(content: np.ndarray, limits: AudioLimits) -> np.ndarray:
    """Turn a sound into the input or target of a network.

    Args:
        content: Result of `load`.
        limits: Limits of this side.

    Returns:
        The scaled spectrogram as one channel.
    """
    return ((spectrogram(content, limits) - MIDDLE) / SCALE).astype(np.float32)[None]


def load_array(value: str | Path, limits: AudioLimits) -> np.ndarray:
    """Read one sound for the network, or take the result from the cache.

    Args:
        value: Full path.
        limits: Limits of this side.

    Returns:
        Result of `to_array`.
    """
    return cached(
        read_content(str(value)),
        {"array": limits.model_dump()},
        lambda: to_array(load(value, limits), limits),
    )


def from_array(array: np.ndarray, limits: AudioLimits) -> np.ndarray:
    """Turn a generated spectrogram into a sound. The phase is estimated, so it sounds artificial.

    Args:
        array: Scaled spectrogram as one channel.
        limits: Limits of this side.

    Returns:
        Samples from -1 to 1 by time.
    """
    decibels = torch.from_numpy(np.asarray(array[0], dtype=np.float32) * SCALE + MIDDLE)
    with torch.no_grad():
        signal = _sound_transform(limits)(10 ** (decibels.clamp(QUIET, 80) / 10)).numpy()
    signal = np.nan_to_num(signal)[: limits.samples]
    signal = np.pad(signal, (0, limits.samples - len(signal)))
    return np.asarray(signal / max(1.0, float(np.abs(signal).max())), dtype=np.float32)


def array_shape(limits: AudioLimits) -> tuple[int, int, int]:
    """Give the shape of `to_array`.

    Args:
        limits: Limits of this side.

    Returns:
        Channels, mel bands and columns.
    """
    return 1, limits.mel_bands, limits.frames


{% include "data/audio/inspect.py" %}


def check(value: str | Path, limits: AudioLimits) -> Inspection:
    """Check and describe one sound.

    Args:
        value: Full path.
        limits: Limits of this side.

    Returns:
        The description. The warnings `cut_off` and `filled_with_silence` mean that the model sees
        another length.
    """
    result = inspect(str(value), limits)
    difference = result.description["duration_seconds"] - limits.seconds
    if abs(difference) > 0.01:
        result.warnings.append("cut_off" if difference > 0 else "filled_with_silence")
    return result


def similarity_vectors(contents: list[np.ndarray], limits: AudioLimits) -> np.ndarray:
    """Turn sounds into rows that can be compared.

    Args:
        contents: Results of `load`, or generated sounds.
        limits: Limits of this side.

    Returns:
        One row for each sound. Compare rows with `DISTANCE`.
    """
    rows = np.stack([spectrogram(content, limits).ravel() for content in contents])
    return (rows / rows.shape[1]).astype(np.float32)


def write(content: np.ndarray, path: Path, limits: AudioLimits, *, generated: bool) -> Path:
    """Write a sound as WAV.

    Args:
        content: Samples from -1 to 1 by time.
        path: Destination without a suffix.
        limits: Limits of this side.
        generated: Whether to mark the file as generated in its metadata.

    Returns:
        The file.
    """
    file = path.with_name(f"{path.name}.wav")
    with soundfile.SoundFile(file, "w", limits.sample_rate, 1, "PCM_16") as stream:
        if generated:
            stream.comment = MARK
        stream.write(content)
    return file


def is_marked(path: Path) -> bool:
    """Tell whether the metadata says that a sound was generated.

    Args:
        path: Sound file.

    Returns:
        Whether `write` marked it.
    """
    unreadable = (soundfile.SoundFileError, RuntimeError)
    with contextlib.suppress(*unreadable), soundfile.SoundFile(path) as stream:
        return MARK in str(stream.comment)
    return False


def to_html(content: np.ndarray, limits: AudioLimits) -> str:
    """Play a sound inside a page, without its name or metadata.

    Args:
        content: Samples from -1 to 1 by time.
        limits: Limits of this side.

    Returns:
        An HTML element.
    """
    stream = io.BytesIO()
    soundfile.write(stream, content, limits.sample_rate, format="WAV", subtype="PCM_16")
    data = base64.b64encode(stream.getvalue()).decode()
    return f'<audio controls src="data:audio/wav;base64,{data}"></audio>'
