{% set output = cookiecutter.output_resource %}
{% set can_align = cookiecutter.__r2r_pair in ["I2I", "A2A"] %}
{% if output == "text" %}
"""The text decoder: predicts one byte after another. It does not know what the input is."""

import torch
from torch import Tensor, nn
from torch.nn import functional

from ..text import END, PADDING, START, SYMBOLS


class Decoder(nn.Module):
    """A small transformer that reads the encoded input through cross-attention."""

    def __init__(self, length: int, *, width: int, heads: int, layers: int) -> None:
        """Create the layers.

        Args:
            length: Largest number of symbols.
            width: Size of the vectors.
            heads: Attention heads.
            layers: Number of transformer layers.
        """
        super().__init__()
        self.length = length
        self.symbols = nn.Embedding(SYMBOLS, width, padding_idx=PADDING)
        self.positions = nn.Parameter(torch.randn(1, length, width) * 0.02)
        layer = nn.TransformerDecoderLayer(
            width,
            heads,
            4 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerDecoder(layer, layers)
        self.scores = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, SYMBOLS))

    def forward(self, symbols: Tensor, memory: Tensor, ignored: Tensor) -> Tensor:
        """Predict the next symbol at every position.

        Args:
            symbols: Symbols by text and position.
            memory: Vectors from the encoder.
            ignored: Which vectors are only filled up.

        Returns:
            Scores by text, position and symbol.
        """
        length = symbols.shape[1]
        # A position must not see the symbols after it.
        mask = torch.ones(length, length, dtype=torch.bool, device=symbols.device).triu(1)
        vectors = self.symbols(symbols) + self.positions[:, :length]
        vectors = self.layers(
            vectors, memory, tgt_mask=mask, tgt_is_causal=True, memory_key_padding_mask=ignored
        )
        result: Tensor = self.scores(vectors)
        return result

    def loss(self, targets: Tensor, memory: Tensor, ignored: Tensor) -> Tensor:
        """Measure how well the next symbols are predicted.

        Args:
            targets: Symbols of the right texts.
            memory: Vectors from the encoder.
            ignored: Which vectors are only filled up.

        Returns:
            One number.
        """
        scores = self(targets[:, :-1], memory, ignored)
        return functional.cross_entropy(
            scores.transpose(1, 2), targets[:, 1:], ignore_index=PADDING
        )

    def generate(
        self,
        memory: Tensor,
        ignored: Tensor,
        random: torch.Generator,
        *,
        temperature: float,
    ) -> Tensor:
        """Write texts, one symbol after another.

        Args:
            memory: Vectors from the encoder.
            ignored: Which vectors are only filled up.
            random: Random generator on the CPU.
            temperature: 0 always takes the most likely symbol.

        Returns:
            Symbols by text and position.
        """
        symbols = torch.full((len(memory), 1), START, device=memory.device)
        finished = torch.zeros(len(memory), dtype=torch.bool, device=memory.device)
        while symbols.shape[1] < self.length and not finished.all():
            scores = self(symbols, memory, ignored)[:, -1]
            if temperature > 0:
                shares = (scores.float() / temperature).softmax(dim=1).cpu()
                following = torch.multinomial(shares, 1, generator=random)[:, 0].to(memory.device)
            else:
                following = scores.argmax(dim=1)
            following = following.masked_fill(finished, PADDING)
            finished |= following == END
            symbols = torch.cat([symbols, following[:, None]], dim=1)
        return symbols
{% else %}
"""The {{ output }} decoder: turns noise into {{ "an image" if output == "image" else "a log-mel spectrogram" }} step by step. It does not know what the input is.

It is trained with conditional flow matching: the network learns in which direction to change a
mixture of noise and a real output.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional

from .encoder import sine_positions

# Share of the training samples that do not see their input. Generation compares both cases.
WITHOUT_INPUT = 0.1


class ConditionedConvolution(nn.Module):
    """Two convolutions that depend on the noise level and the input."""

    def __init__(self, channels: int, new_channels: int, width: int) -> None:
        """Create the layers.

        Args:
            channels: Input channels.
            new_channels: Output channels.
            width: Size of the condition.
        """
        super().__init__()
        self.first = nn.Sequential(
            nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, new_channels, 3, padding=1)
        )
        self.condition = nn.Linear(width, 2 * new_channels)
        self.norm = nn.GroupNorm(8, new_channels)
        self.second = nn.Conv2d(new_channels, new_channels, 3, padding=1)
        self.shortcut = (
            nn.Identity() if channels == new_channels else nn.Conv2d(channels, new_channels, 1)
        )
        # The block starts without an effect, which makes training stable.
        nn.init.zeros_(self.second.weight)
        nn.init.zeros_(self.second.bias)  # type: ignore[arg-type]

    def forward(self, values: Tensor, condition: Tensor) -> Tensor:
        """Refine a grid of values.

        Args:
            values: Values by sample, channel, row and column.
            condition: One vector for each sample.

        Returns:
            Values with the new number of channels.
        """
        scale, shift = self.condition(condition)[:, :, None, None].chunk(2, dim=1)
        changed = self.norm(self.first(values)) * (1 + scale) + shift
        result: Tensor = self.shortcut(values) + self.second(functional.silu(changed))
        return result


class ConditionedAttention(nn.Module):
    """Relates positions to each other and to the encoded input."""

    def __init__(self, width: int, heads: int) -> None:
        """Create the layers.

        Args:
            width: Size of the vectors.
            heads: Attention heads.
        """
        super().__init__()
        self.positions = nn.MultiheadAttention(width, heads, batch_first=True)
        self.input = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mix = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(width, elementwise_affine=False) for _ in range(3))
        self.condition = nn.Linear(width, 9 * width)
        nn.init.zeros_(self.condition.weight)
        nn.init.zeros_(self.condition.bias)

    def forward(
        self, vectors: Tensor, condition: Tensor, memory: Tensor, ignored: Tensor
    ) -> Tensor:
        """Refine the vectors of all positions.

        Args:
            vectors: Vectors by sample and position.
            condition: One vector for each sample.
            memory: Vectors from the encoder.
            ignored: Which vectors from the encoder are only filled up.

        Returns:
            Vectors of the same shape.
        """
        parts = self.condition(condition)[:, None].chunk(9, dim=-1)

        def prepare(step: int, values: Tensor) -> Tensor:
            result: Tensor = self.norms[step](values) * (1 + parts[3 * step]) + parts[3 * step + 1]
            return result

        query = prepare(0, vectors)
        changes = self.positions(query, query, query, need_weights=False)[0]
        vectors = vectors + (1 + parts[2]) * changes
        changes = self.input(
            prepare(1, vectors), memory, memory, key_padding_mask=ignored, need_weights=False
        )[0]
        vectors = vectors + (1 + parts[5]) * changes
        return vectors + (1 + parts[8]) * self.mix(prepare(2, vectors))


def average_vectors(memory: Tensor, ignored: Tensor) -> Tensor:
    """Average the vectors of each sample, without those that are only filled up.

    Args:
        memory: Vectors from the encoder.
        ignored: Which vectors are only filled up.

    Returns:
        One vector for each sample.
    """
    used = (~ignored)[..., None].to(memory.dtype)
    return (memory * used).sum(dim=1) / used.sum(dim=1).clamp(min=1)


class Decoder(nn.Module):
    """A small U-Net. It reads the encoded input through cross-attention at a quarter of the size."""

    def __init__(
        self,
        shape: tuple[int, int, int],
        *,
        width: int,
        heads: int,
        layers: int,
        channels: int,
        matching_weight: float,
{% if can_align %}
        aligned_pairs: bool,
{% endif %}
    ) -> None:
        """Create the layers.

        Args:
            shape: Channels, rows and columns of an output.
            width: Size of the vectors.
            heads: Attention heads.
            layers: Number of attention layers.
            channels: Channels at half of the size.
            matching_weight: Weight of the additional loss described in `loss`.
{% if can_align %}
            aligned_pairs: Whether the decoder also sees the input itself, position by position.
{% endif %}
        """
        super().__init__()
        self.shape, self.matching_weight = shape, matching_weight
{% if can_align %}
        self.aligned_pairs = aligned_pairs
        first = shape[0] * (2 if aligned_pairs else 1)
{% else %}
        first = shape[0]
{% endif %}
        self.no_input = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.time = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.summary = nn.Linear(width, width)
        self.enter = nn.Conv2d(first, channels, 4, stride=2, padding=1)
        self.half_down = ConditionedConvolution(channels, channels, width)
        self.shrink = nn.Conv2d(channels, width, 3, stride=2, padding=1)
        self.quarter_down = ConditionedConvolution(width, width, width)
        self.positions = nn.Parameter(sine_positions(shape[1] // 4, shape[2] // 4, width))
        self.attention = nn.ModuleList(ConditionedAttention(width, heads) for _ in range(layers))
        self.quarter_up = ConditionedConvolution(width, width, width)
        self.grow = nn.Sequential(nn.Conv2d(width, 4 * channels, 1), nn.PixelShuffle(2))
        self.half_up = ConditionedConvolution(2 * channels, channels, width)
        last = nn.Conv2d(channels, 4 * shape[0], 3, padding=1)
        nn.init.zeros_(last.weight)
        self.leave = nn.Sequential(nn.GroupNorm(8, channels), nn.SiLU(), last, nn.PixelShuffle(2))
        # Used only during training, for the additional loss.
        self.describe_input = nn.Linear(width, width)
        self.describe_output = nn.Sequential(
            nn.Conv2d(shape[0], 32, 4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, width, 4, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(16 * width, width),
        )

    def forward(
        self,
        mixture: Tensor,
        time: Tensor,
        memory: Tensor,
        ignored: Tensor,
{% if can_align %}
        aligned: Tensor | None = None,
{% endif %}
    ) -> Tensor:
        """Predict the direction from noise to a real output.

        Args:
            mixture: Mixture of noise and output.
            time: Share of the output in each mixture, from 0 to 1.
            memory: Vectors from the encoder.
            ignored: Which vectors are only filled up.
{% if can_align %}
            aligned: The input itself, if pairs are aligned.
{% endif %}

        Returns:
            A direction for each value of the mixture.
        """
        angles = time[:, None] * torch.exp(torch.linspace(0, 6.9, 32, device=time.device))
        condition = self.time(torch.cat([angles.sin(), angles.cos()], dim=1))
        condition = functional.silu(condition + self.summary(average_vectors(memory, ignored)))
{% if can_align %}
        if self.aligned_pairs and aligned is not None:
            mixture = torch.cat([mixture, aligned], dim=1)
{% endif %}
        half = self.half_down(self.enter(mixture), condition)
        quarter = self.quarter_down(self.shrink(half), condition)
        vectors = quarter.flatten(2).transpose(1, 2) + self.positions
        for layer in self.attention:
            vectors = layer(vectors, condition, memory, ignored)
        quarter = self.quarter_up(vectors.transpose(1, 2).reshape(quarter.shape), condition)
        half = self.half_up(torch.cat([self.grow(quarter), half], dim=1), condition)
        result: Tensor = self.leave(half)
        return result

    def loss(
        self,
        targets: Tensor,
        memory: Tensor,
        ignored: Tensor,
{% if can_align %}
        aligned: Tensor | None = None,
{% endif %}
    ) -> Tensor:
        """Measure how well the direction is predicted.

        The main loss tells the encoder only slowly which details of an input matter. So a second
        loss teaches it to recognize which output of the batch belongs to which input.

        Args:
            targets: The right outputs.
            memory: Vectors from the encoder.
            ignored: Which vectors are only filled up.
{% if can_align %}
            aligned: The inputs themselves, if pairs are aligned.
{% endif %}

        Returns:
            One number.
        """
        number, device = len(targets), targets.device
        hidden = torch.rand(number, device=device) < WITHOUT_INPUT
        seen = torch.where(hidden[:, None, None], self.no_input, memory)
        # Most steps train on noisy mixtures, which decide the overall content.
        time = torch.sigmoid(torch.randn(number, device=device) - 1)
        noise, share = torch.randn_like(targets), time[:, None, None, None]
        mixture = (1 - share) * noise + share * targets
        direction = self(mixture, time, seen, ignored{% if can_align %}, aligned{% endif %})
        loss = (direction - (targets - noise)).square().mean()
        if self.matching_weight and number > 1:
            first = functional.normalize(
                self.describe_input(average_vectors(memory, ignored)), dim=1
            )
            second = functional.normalize(self.describe_output(targets), dim=1)
            similar, own = first @ second.T / 0.1, torch.arange(number, device=device)
            both = functional.cross_entropy(similar, own) + functional.cross_entropy(similar.T, own)
            loss = loss + self.matching_weight * both / 2
        return loss

    def generate(
        self,
        memory: Tensor,
        ignored: Tensor,
        random: torch.Generator,
        *,
        steps: int,
        guidance: float,
{% if can_align %}
        aligned: Tensor | None = None,
{% endif %}
    ) -> Tensor:
        """Turn noise into outputs.

        Args:
            memory: Vectors from the encoder.
            ignored: Which vectors are only filled up.
            random: Random generator on the CPU, so that every device starts from the same noise.
            steps: Number of steps. More steps are slower and a little better.
            guidance: 1 uses the input as it is; higher values follow it more strictly.
{% if can_align %}
            aligned: The inputs themselves, if pairs are aligned.
{% endif %}

        Returns:
            Values by sample, channel, row and column.
        """
        values = torch.randn(len(memory), *self.shape, generator=random).to(memory.device)
        for step in range(steps):
            time = torch.full((len(values),), step / steps, device=values.device)
            direction = self(values, time, memory, ignored{% if can_align %}, aligned{% endif %})
            if guidance != 1:
                hidden = self.no_input.expand_as(memory)
                without = self(values, time, hidden, ignored{% if can_align %}, aligned{% endif %})
                direction = without + guidance * (direction - without)
            values = values + direction / steps
        return values
{% endif %}
