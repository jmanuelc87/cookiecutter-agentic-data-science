{% set type = cookiecutter.data_type %}
{% set decodes = cookiecutter.task in ["anomaly_detection", "clustering"] %}
"""How samples become tensors, and the part of the network that reads them.

Nothing here knows the task. Everything in `Inputs` that is learned comes from the rows given to
`fit`, which are training rows only.
"""

{% if type == "text" %}
from collections import Counter
{% endif %}
from typing import Any, Self

import numpy as np
import torch
from torch import Tensor, nn
{% if type == "text" and decodes %}
from torch.nn import functional
{% endif %}

from .. import samples
from ..config import AugmentationConfig, PreprocessingConfig

# Tensors by name, as the models of Hugging Face expect them.
Batch = dict[str, Tensor]


{% if type == "text" %}
def tokenize(text: str) -> list[str]:
    """Divide a text into words, punctuation and emoji.

    Args:
        text: Cleaned text.

    Returns:
        Its parts, in order.
    """
    return samples.TOKEN_PATTERN.findall(text)


def augment(part: np.ndarray, settings: AugmentationConfig, rng: np.random.Generator) -> np.ndarray:
    """Hide some words of a training text.

    Args:
        part: Token numbers.
        settings: Strength of the changes.
        rng: Random generator.

    Returns:
        A changed copy.
    """
    return np.where(rng.random(len(part)) < settings.word_dropout, Inputs.UNKNOWN, part)


class Inputs:
    """Turn texts into token numbers, with a vocabulary from the training texts."""

    PADDING, UNKNOWN = 0, 1

    def __init__(self, preprocessing: dict[str, Any], augmentation: dict[str, Any]) -> None:
        """Store the settings.

        Args:
            preprocessing: Fields of `PreprocessingConfig`. The texts are already cleaned.
            augmentation: Fields of `AugmentationConfig`.
        """
        self.preprocessing = PreprocessingConfig(**preprocessing)
        self.augmentation = AugmentationConfig(**augmentation)
        self.vocabulary: list[str] = []
        self.numbers: dict[str, int] = {}

    def fit(self, values: np.ndarray) -> Self:
        """Collect the words that occur at least twice.

        Args:
            values: Training texts.

        Returns:
            The fitted object.
        """
        counts = Counter(token for value in values for token in tokenize(value))
        words = [token for token, count in counts.most_common(20_000) if count >= 2]
        return self.restore({"vocabulary": words})

    def state(self) -> dict[str, Any]:
        """Collect what `fit` learned.

        Returns:
            Content that can be stored as JSON.
        """
        return {"vocabulary": self.vocabulary}

    def restore(self, state: dict[str, Any]) -> Self:
        """Take over the result of an earlier `fit`.

        Args:
            state: Result of `state`.

        Returns:
            The fitted object.
        """
        self.vocabulary = state["vocabulary"]
        self.numbers = {word: number for number, word in enumerate(self.vocabulary, start=2)}
        return self

    def parts(self, value: str) -> list[np.ndarray]:
        """Prepare one text for prediction.

        Args:
            value: Cleaned text.

        Returns:
            One array of token numbers.
        """
        numbers = [self.numbers.get(token, self.UNKNOWN) for token in tokenize(value)]
        return [np.array(numbers or [self.UNKNOWN], dtype=np.int64)]

    def training_part(self, value: str, rng: np.random.Generator) -> np.ndarray:
        """Prepare one text for training, with augmentation.

        Args:
            value: Cleaned text.
            rng: Random generator.

        Returns:
            Token numbers.
        """
        return augment(self.parts(value)[0], self.augmentation, rng)

    def collate(self, parts: list[np.ndarray]) -> Batch:
        """Join texts of different lengths.

        Args:
            parts: Results of `parts` or `training_part`.

        Returns:
            Token numbers, filled up with `PADDING`.
        """
        tokens = [torch.from_numpy(part) for part in parts]
        return {"tokens": nn.utils.rnn.pad_sequence(tokens, batch_first=True)}

    @property
    def shape(self) -> list[int]:
        """Number of different tokens."""
        return [len(self.vocabulary) + 2]


class SampleEncoder(nn.Module):
    """Average the embeddings of all words."""

    def __init__(self, shape: list[int], *, width: int, embedding_size: int) -> None:
        """Create the layers.

        Args:
            shape: `Inputs.shape`.
            width: Size of the embedding of each word.
            embedding_size: Size of the result.
        """
        super().__init__()
        # AGENT:EXTEND network-architecture
        # Keep the arguments and the size of the result; `SampleDecoder` depends on them.
        self.words = nn.Embedding(shape[0], width, padding_idx=Inputs.PADDING)
        self.output = nn.Linear(width, embedding_size)

    def forward(self, batch: Batch) -> Tensor:
        """Encode texts.

        Args:
            batch: Result of `Inputs.collate`.

        Returns:
            One row for each text.
        """
        tokens = batch["tokens"]
        present = (tokens != Inputs.PADDING).unsqueeze(2)
        average = (self.words(tokens) * present).sum(dim=1) / present.sum(dim=1).clamp(min=1)
        result: Tensor = self.output(average)
        return result
{% if decodes %}


class SampleDecoder(nn.Module):
    """Predict which words a text has, from its embedding."""

    def __init__(self, shape: list[int], *, width: int, embedding_size: int) -> None:
        """Create the layers.

        Args:
            shape: `Inputs.shape`.
            width: Not used, because one layer is enough for texts.
            embedding_size: Size of the embedding.
        """
        super().__init__()
        self.output = nn.Linear(embedding_size, shape[0])

    def errors(self, embeddings: Tensor, batch: Batch) -> Tensor:
        """Compare the predicted words with the actual words.

        Args:
            embeddings: Result of `SampleEncoder`.
            batch: What the encoder has read.

        Returns:
            Kullback-Leibler divergence of each text; 0 is a perfect prediction.
        """
        predicted = self.output(embeddings).log_softmax(dim=1)
        counts = torch.zeros_like(predicted)
        tokens = batch["tokens"]
        counts.scatter_add_(1, tokens, (tokens != Inputs.PADDING).to(predicted.dtype))
        actual = counts / counts.sum(dim=1, keepdim=True).clamp(min=1)
        return functional.kl_div(predicted, actual, reduction="none").sum(dim=1)
{% endif %}
{% else %}
{% if type == "image" %}
def augment(part: np.ndarray, settings: AugmentationConfig, rng: np.random.Generator) -> np.ndarray:
    """Move a training image a little and add noise.

    Args:
        part: Colors from 0 to 1, by channel, row and column.
        settings: Strength of the changes.
        rng: Random generator.

    Returns:
        A changed copy.
    """
    limits = [int(settings.shift * size) for size in part.shape[1:]]
    down, right = (int(rng.integers(-limit, limit + 1)) for limit in limits)
    rows = np.clip(np.arange(part.shape[1]) - down, 0, part.shape[1] - 1)
    columns = np.clip(np.arange(part.shape[2]) - right, 0, part.shape[2] - 1)
    moved = part[:, rows][:, :, columns]
    return moved + rng.normal(0, settings.noise, moved.shape).astype(np.float32)
{% else %}
def augment(part: np.ndarray, settings: AugmentationConfig, rng: np.random.Generator) -> np.ndarray:
    """Change the volume of a training clip a little and add noise.

    Args:
        part: Energy in decibels, by channel, mel band and time.
        settings: Strength of the changes.
        rng: Random generator.

    Returns:
        A changed copy.
    """
    gain = rng.uniform(-settings.gain_db, settings.gain_db)
    return part + (gain + rng.normal(0, settings.noise_db, part.shape)).astype(np.float32)


def clip_starts(length: int, clip: int, long_files: str) -> list[int]:
    """Find where the clips of a recording start.

    Args:
        length: Length of the recording.
        clip: Length of a clip, in the same unit.
        long_files: `segments` for clips that cover everything, `center` for the one in the middle.

    Returns:
        Start of each clip. The last one ends with the recording, so it can overlap.
    """
    if length <= clip:
        return [0]
    if long_files == "center":
        return [(length - clip) // 2]
    starts = list(range(0, length - clip + 1, clip))
    return starts if starts[-1] == length - clip else [*starts, length - clip]
{% endif %}


class Inputs:
    """Turn {{ "images" if type == "image" else "recordings" }} into arrays of the same size and scale."""

    def __init__(self, preprocessing: dict[str, Any], augmentation: dict[str, Any]) -> None:
        """Store the settings.

        Args:
            preprocessing: Fields of `PreprocessingConfig`.
            augmentation: Fields of `AugmentationConfig`.
        """
        self.preprocessing = PreprocessingConfig(**preprocessing)
        self.augmentation = AugmentationConfig(**augmentation)
        self.mean = np.zeros(1)
        self.spread = np.ones(1)

    def fit(self, values: np.ndarray) -> Self:
        """Compute the average and the spread of each {{ "color channel" if type == "image" else "mel band" }}.

        Args:
            values: Full paths of the training files.

        Returns:
            The fitted object.
        """
        averages, squares = [], []
        for value in values:
{% if type == "image" %}
            content = self._load(value)
            averages.append(content.mean(axis=(1, 2)))
            squares.append((content.astype(np.float64) ** 2).mean(axis=(1, 2)))
{% else %}
            content = samples.load(value, self.preprocessing)
            averages.append(content.mean(axis=1))
            squares.append((content.astype(np.float64) ** 2).mean(axis=1))
{% endif %}
        mean = np.mean(averages, axis=0, dtype=float)
        spread = np.sqrt(np.maximum(np.mean(squares, axis=0) - mean**2, 1e-6))
        return self.restore({"mean": mean, "spread": spread})

    def state(self) -> dict[str, Any]:
        """Collect what `fit` learned.

        Returns:
            Content that can be stored as JSON.
        """
        return {"mean": self.mean.tolist(), "spread": self.spread.tolist()}

    def restore(self, state: dict[str, Any]) -> Self:
        """Take over the result of an earlier `fit`.

        Args:
            state: Result of `state`.

        Returns:
            The fitted object.
        """
        self.mean = np.asarray(state["mean"], dtype=float)
        self.spread = np.asarray(state["spread"], dtype=float)
        return self

{% if type == "image" %}
    def _load(self, value: str) -> np.ndarray:
        return samples.load(value, self.preprocessing).astype(np.float32) / 255

    def parts(self, value: str) -> list[np.ndarray]:
        """Prepare one image for prediction.

        Args:
            value: Full path.

        Returns:
            One array.
        """
        return [self._load(value)]

    def training_part(self, value: str, rng: np.random.Generator) -> np.ndarray:
        """Prepare one image for training, with augmentation.

        Args:
            value: Full path.
            rng: Random generator.

        Returns:
            One array.
        """
        return augment(self._load(value), self.augmentation, rng)
{% else %}
    @property
    def _frames(self) -> int:
        settings = self.preprocessing
        clip = int(settings.clip_seconds * settings.sample_rate)
        return 1 + max(0, clip - settings.window) // settings.hop

    def _load(self, value: str) -> np.ndarray:
        """Load a whole recording, filled with silence if it is shorter than one clip."""
        content = samples.load(value, self.preprocessing)
        missing = max(0, self._frames - content.shape[1])
        return np.pad(content, ((0, 0), (0, missing)), constant_values=samples.SILENCE)

    def parts(self, value: str) -> list[np.ndarray]:
        """Prepare one recording for prediction. Its clips are combined after the network.

        Args:
            value: Full path.

        Returns:
            One array for each clip.
        """
        content = self._load(value)
        starts = clip_starts(content.shape[1], self._frames, self.preprocessing.long_files)
        return [content[None, :, start : start + self._frames] for start in starts]

    def training_part(self, value: str, rng: np.random.Generator) -> np.ndarray:
        """Prepare one clip from a random position for training, with augmentation.

        Args:
            value: Full path.
            rng: Random generator.

        Returns:
            One array.
        """
        content = self._load(value)
        start = int(rng.integers(0, content.shape[1] - self._frames + 1))
        clip = content[None, :, start : start + self._frames]
        return augment(clip, self.augmentation, rng)
{% endif %}

    def collate(self, parts: list[np.ndarray]) -> Batch:
        """Join arrays and scale them with the values from the training data.

        Args:
            parts: Results of `parts` or `training_part`.

        Returns:
            One tensor.
        """
{% if type == "image" %}
        mean, spread = self.mean[:, None, None], self.spread[:, None, None]
{% else %}
        mean, spread = self.mean[:, None], self.spread[:, None]
{% endif %}
        values = (np.stack(parts) - mean) / spread
        return {"values": torch.from_numpy(values.astype(np.float32))}

    @property
    def shape(self) -> list[int]:
        """Size of one array without the number of samples."""
{% if type == "image" %}
        settings = self.preprocessing
        return [len(settings.color_mode), settings.height, settings.width]
{% else %}
        return [1, self.preprocessing.mel_bands, self._frames]
{% endif %}


def _reduced(size: int) -> int:
    """Compute the size after three layers that halve it."""
    for _ in range(3):
        size = (size + 1) // 2
    return size


class SampleEncoder(nn.Module):
    """A small convolutional network."""

    def __init__(self, shape: list[int], *, width: int, embedding_size: int) -> None:
        """Create the layers.

        Args:
            shape: `Inputs.shape`.
            width: Channels of the first layer; each further layer has twice as many.
            embedding_size: Size of the result.
        """
        super().__init__()
        # AGENT:EXTEND network-architecture
        # Keep the arguments and the size of the result{% if decodes %}; `SampleDecoder` depends on them{% endif %}.
        layers: list[nn.Module] = []
        channels = shape[0]
        for size in (width, 2 * width, 4 * width):
            layers += [
                nn.Conv2d(channels, size, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(1, size),
                nn.ReLU(),
            ]
            channels = size
        self.layers = nn.Sequential(*layers)
{% if type == "image" %}
        n_values = channels * _reduced(shape[1]) * _reduced(shape[2])
{% else %}
        n_values = channels * _reduced(shape[1])
{% endif %}
        self.output = nn.Linear(n_values, embedding_size)

    def forward(self, batch: Batch) -> Tensor:
        """Encode {{ "images" if type == "image" else "clips" }}.

        Args:
            batch: Result of `Inputs.collate`.

        Returns:
            One row for each {{ "image" if type == "image" else "clip" }}.
        """
{% if type == "image" %}
        result: Tensor = self.output(self.layers(batch["values"]).flatten(1))
{% else %}
        # The average over time does not depend on when something happens in the clip.
        result: Tensor = self.output(self.layers(batch["values"]).mean(dim=3).flatten(1))
{% endif %}
        return result
{% if decodes %}


class SampleDecoder(nn.Module):
    """Reproduce {{ "images" if type == "image" else "spectrograms" }} from their embeddings."""

    def __init__(self, shape: list[int], *, width: int, embedding_size: int) -> None:
        """Create the layers.

        Args:
            shape: `Inputs.shape`.
            width: Same value as for `SampleEncoder`.
            embedding_size: Size of the embedding.
        """
        super().__init__()
        self.start = [4 * width, _reduced(shape[1]), _reduced(shape[2])]
        self.input = nn.Linear(embedding_size, int(np.prod(self.start)))
        self.layers = nn.Sequential(
            nn.ReLU(),
            nn.ConvTranspose2d(4 * width, 2 * width, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(2 * width, width, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(width, shape[0], kernel_size=4, stride=2, padding=1),
        )

    def errors(self, embeddings: Tensor, batch: Batch) -> Tensor:
        """Compare the reproduced values with the actual values.

        Args:
            embeddings: Result of `SampleEncoder`.
            batch: What the encoder has read.

        Returns:
            Mean squared error of each row.
        """
        actual = batch["values"]
        result = self.layers(self.input(embeddings).unflatten(1, self.start))
        # Sizes that are not multiples of 8 are rounded up by the encoder.
        reproduced = result[:, :, : actual.shape[2], : actual.shape[3]]
        return (reproduced - actual).square().flatten(1).mean(dim=1)
{% endif %}
{% endif %}
