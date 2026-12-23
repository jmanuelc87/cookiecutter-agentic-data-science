{% set text = cookiecutter.input_resource == "text" %}
"""The encoder: turns {{ {"text": "a text", "image": "an image", "audio": "a sound"}[cookiecutter.input_resource] }} into a sequence of vectors. It does not know what the output is."""

import torch
from torch import Tensor, nn

{% if text %}
from ..text import PADDING, SYMBOLS

{% endif %}

def sine_positions(rows: int, columns: int, width: int) -> Tensor:
    """Create a different vector for each position of a grid. Neighbors get similar vectors.

    Args:
        rows: Rows of the grid.
        columns: Columns of the grid.
        width: Size of a vector, a multiple of 4.

    Returns:
        One vector for each position, as one batch.
    """
    part = width // 4
    frequencies = 100 ** -(torch.arange(part) / part)
    grid = torch.meshgrid(torch.arange(rows), torch.arange(columns), indexing="ij")
    angles = [axis.flatten()[:, None] * frequencies for axis in grid]
    return torch.cat([wave for angle in angles for wave in (angle.sin(), angle.cos())], dim=1)[None]


{% if not text %}
class Refine(nn.Module):
    """Two convolutions whose result is added to their input."""

    def __init__(self, channels: int) -> None:
        """Create the layers.

        Args:
            channels: Input and output channels.
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, values: Tensor) -> Tensor:
        """Refine a grid of values.

        Args:
            values: Values by sample, channel, row and column.

        Returns:
            Values of the same shape.
        """
        result: Tensor = values + self.layers(values)
        return result


{% endif %}
class Encoder(nn.Module):
{% if text %}
    """A small transformer that reads the bytes of a text."""

    def __init__(self, length: int, *, width: int, heads: int, layers: int) -> None:
        """Create the layers.

        Args:
            length: Largest number of symbols.
            width: Size of the vectors.
            heads: Attention heads.
            layers: Number of transformer layers.
        """
        super().__init__()
        self.symbols = nn.Embedding(SYMBOLS, width, padding_idx=PADDING)
        self.positions = nn.Parameter(sine_positions(1, length, 2 * width)[..., width:].clone())
{% else %}
    """Cuts {{ "an image" if cookiecutter.input_resource == "image" else "a log-mel spectrogram" }} into patches of 4 x 4 that overlap a little, then relates them to each other."""

    def __init__(
        self,
        shape: tuple[int, int, int],
        *,
        width: int,
        heads: int,
        layers: int,
        channels: int,
    ) -> None:
        """Create the layers.

        Args:
            shape: Channels, rows and columns of an input.
            width: Size of the vectors.
            heads: Attention heads.
            layers: Number of transformer layers.
            channels: Channels of the first convolutions.
        """
        super().__init__()
        self.patches = nn.Sequential(
            nn.Conv2d(shape[0], channels, 4, stride=2, padding=1),
            Refine(channels),
            nn.Conv2d(channels, width, 4, stride=2, padding=1),
            Refine(width),
        )
        self.positions = nn.Parameter(sine_positions(shape[1] // 4, shape[2] // 4, width))
{% endif %}
        layer = nn.TransformerEncoderLayer(
            width,
            heads,
            4 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        """Encode a batch of inputs.

        Args:
{% if text %}
            inputs: Symbols by text and position.
{% else %}
            inputs: Values by sample, channel, row and column.
{% endif %}

        Returns:
            Vectors by sample and position, and which positions are only filled up.
        """
{% if text %}
        ignored = inputs == PADDING
        vectors = self.symbols(inputs) + self.positions[:, : inputs.shape[1]]
{% else %}
        vectors = self.patches(inputs).flatten(2).transpose(1, 2) + self.positions
        ignored = torch.zeros(vectors.shape[:2], dtype=torch.bool, device=vectors.device)
{% endif %}
        return self.norm(self.layers(vectors, src_key_padding_mask=ignored)), ignored
