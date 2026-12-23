{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set can_align = cookiecutter.__r2r_pair in ["I2I", "A2A"] %}
"""The network that is trained from random weights: one encoder and one decoder."""

import argparse
import sys
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from ..config import TrainingConfig
from ..resources import input_kind, output_kind
from .decoder import Decoder
from .encoder import Encoder

if torch.backends.mps.is_available():
    # On Apple processors, convolutions are much faster without this older library.
    torch.backends.nnpack.set_flags(False)


def join(arrays: list[np.ndarray], device: torch.device) -> Tensor:
    """Make one batch from several samples.

    Args:
        arrays: Results of `load_array`.
        device: Where the batch is needed.

    Returns:
        The batch.{% if "text" in [input, output] %} Shorter texts are filled up.{% endif %}

    """
{% if "text" in [input, output] %}
    if arrays[0].ndim == 1:
        texts = [torch.from_numpy(array) for array in arrays]
        padding = {{ "input" if input == "text" else "output" }}_kind.PADDING
        return nn.utils.rnn.pad_sequence(texts, batch_first=True, padding_value=padding).to(device)
{% endif %}
    # New and cached files can differ in memory layout, which would change the result a little.
    return torch.from_numpy(np.ascontiguousarray(np.stack(arrays))).to(device)


class Network(nn.Module):
    """Encoder and decoder together. `pretrained.py` could offer the same three methods."""

    def __init__(self, config: TrainingConfig) -> None:
        """Create the network with random weights.

        Args:
            config: Training settings.
        """
        super().__init__()
        self.config = config
        model, limits = config.model, config.preprocessing
        size = {"width": model.width, "heads": model.heads}
{% if input == "text" %}
        # A character has at most four bytes. Two symbols mark the start and the end.
        self.encoder = Encoder(
            4 * limits.input.maximum_characters + 2, layers=model.encoder_layers, **size
        )
{% else %}
        self.encoder = Encoder(
            input_kind.array_shape(limits.input),
            layers=model.encoder_layers,
            channels=model.width // 2,
            **size,
        )
{% endif %}
{% if output == "text" %}
{% if input != "text" %}
        # A character has at most four bytes. Two symbols mark the start and the end.
{% endif %}
        self.decoder = Decoder(
            4 * limits.output.maximum_characters + 2, layers=model.decoder_layers, **size
        )
{% else %}
        self.decoder = Decoder(
            output_kind.array_shape(limits.output),
            layers=model.decoder_layers,
            channels=model.width // 2,
            matching_weight=model.matching_weight,
{% if can_align %}
            aligned_pairs=model.aligned_pairs,
{% endif %}
            **size,
        )
{% endif %}

    @property
    def device(self) -> torch.device:
        """Where the weights are."""
        return next(self.parameters()).device

    def loss(self, inputs: list[Any], outputs: list[Any]) -> Tensor:
        """Compute the training loss of one batch.

        Args:
            inputs: Texts, or paths of files.
            outputs: Texts, or paths of files.

        Returns:
            One number.
        """
        limits = self.config.preprocessing
        given = join([input_kind.load_array(value, limits.input) for value in inputs], self.device)
        wanted = join(
            [output_kind.load_array(value, limits.output) for value in outputs], self.device
        )
        memory, ignored = self.encoder(given)
        return self.decoder.loss(wanted, memory, ignored{% if can_align %}, given{% endif %})

    def generate(self, inputs: list[Any], random: torch.Generator) -> list[Any]:
        """Create one output for each input of a batch.

        Args:
            inputs: What `load` returned.
            random: Random generator on the CPU.

        Returns:
            Texts, colors or sounds.
        """
        limits, settings = self.config.preprocessing, self.config.generation
        given = join([input_kind.to_array(value, limits.input) for value in inputs], self.device)
        memory, ignored = self.encoder(given)
        made = self.decoder.generate(
            memory,
            ignored,
            random,
{% if output == "text" %}
            temperature=settings.temperature,
{% else %}
            steps=settings.steps,
            guidance=settings.guidance,
{% if can_align %}
            aligned=given,
{% endif %}
{% endif %}
        )
        arrays = made.{{ "" if output == "text" else "float()." }}cpu().numpy()
        return [output_kind.from_array(array, limits.output) for array in arrays]


{% include "common/network_gpu_check_media.py" %}
