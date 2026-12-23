"""The neural network, its training loop and its scikit-learn interface."""

import argparse
import copy
import random
import sys
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
{% if cookiecutter.task == "classification" %}
from sklearn.base import BaseEstimator, ClassifierMixin
{% elif cookiecutter.task == "anomaly_detection" %}
from sklearn.base import BaseEstimator
{% else %}
from sklearn.base import BaseEstimator, RegressorMixin
{% endif %}
from torch import Tensor, nn

from ..config import read_json, write_json
{% if cookiecutter.task != "forecasting" %}
from ..evaluation import holdout_indices
{% endif %}


def choose_device(requested: str = "auto") -> torch.device:
    """Choose where to train: CUDA, then MPS, then CPU.

    Args:
        requested: `auto`, or the name of a device that must be used.

    Returns:
        An available device.
    """
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    if requested == "auto":
        return torch.device(next((name for name in ("cuda", "mps") if available[name]), "cpu"))
    if not available.get(requested, True):
        raise RuntimeError(f"device {requested} is set in configs/training.yaml but not available")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch.

    Results can still differ slightly between CPU, MPS and CUDA.

    Args:
        seed: Random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TabularNetwork(nn.Module):
    """A small multilayer perceptron for preprocessed tabular data."""

    def __init__(
        self, n_inputs: int, n_outputs: int, hidden_sizes: list[int], dropout: float
    ) -> None:
        """Create the layers.

        Args:
            n_inputs: Number of preprocessed features.
            n_outputs: Number of values predicted for each row.
            hidden_sizes: Width of each hidden layer.
            dropout: Fraction of hidden values dropped during training.
        """
        super().__init__()
        # AGENT:EXTEND network-architecture
        # Every constructor argument must also be returned by {{ {"forecasting": "WindowForecaster", "anomaly_detection": "AutoencoderDetector"}.get(cookiecutter.task, "TabularEstimator") }}.architecture.
        layers: list[nn.Module] = []
        width = n_inputs
        for size in hidden_sizes:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        self.layers = nn.Sequential(*layers, nn.Linear(width, n_outputs))

    def forward(self, inputs: Tensor) -> Tensor:
        """Compute the raw outputs.

        Args:
            inputs: Preprocessed features, one row per example.

        Returns:
            Raw outputs, one row per example.
        """
        outputs: Tensor = self.layers(inputs)
        return outputs


{% if cookiecutter.task in ["classification", "regression"] %}
{% include "common/network_tabular.py" %}
{% elif cookiecutter.task != "clustering" %}
{% include "tasks/" ~ cookiecutter.task ~ "/network.py" %}
{% endif %}


def gpu_check() -> int:
    """Run one tiny training step on the GPU and report the setup.

    Returns:
        Process exit code: 0 only if CUDA works.
    """
    build = torch.version.cuda or "none (no GPU)"
    print(f"PyTorch {torch.__version__}, built for CUDA {build}", flush=True)
    if not torch.cuda.is_available():
        print(
            "CUDA is not available. Check that this machine has an NVIDIA GPU (`nvidia-smi`), that "
            "its driver supports the CUDA version above, and that `make setup-gpu` was run.",
            file=sys.stderr,
        )
        return 1
    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(device)}")
    network = TabularNetwork(n_inputs=4, n_outputs=1, hidden_sizes=[8], dropout=0.0).to(device)
    optimizer = torch.optim.AdamW(network.parameters())
    loss = network(torch.randn(16, 4, device=device)).square().mean()
    loss.backward()
    optimizer.step()
    print(f"One training step worked (loss {loss.item():.4f}).")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["gpu-check"])
    parser.parse_args()
    raise SystemExit(gpu_check())
