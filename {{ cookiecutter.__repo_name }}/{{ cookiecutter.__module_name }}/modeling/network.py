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
{% else %}
from sklearn.base import BaseEstimator, RegressorMixin
{% endif %}
from torch import Tensor, nn

from ..config import read_json, write_json
from ..evaluation import holdout_indices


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
        # Every constructor argument must also be returned by TabularEstimator.architecture.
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


{% if cookiecutter.task == "classification" %}
class TabularEstimator(ClassifierMixin, BaseEstimator):
{% else %}
class TabularEstimator(RegressorMixin, BaseEstimator):
{% endif %}
    """Train `TabularNetwork` through the scikit-learn estimator interface."""

    def __init__(
        self,
        *,
        hidden_sizes: tuple[int, ...] | list[int] = (32,),
        dropout: float = 0.1,
        learning_rate: float = 0.01,
        weight_decay: float = 0.0001,
        batch_size: int = 64,
        max_epochs: int = 100,
        patience: int = 10,
        validation_fraction: float = 0.2,
        split_strategy: str = "random",
        seed: int = 0,
        device: str = "auto",
    ) -> None:
        """Store the settings, as scikit-learn requires.

        Args:
            hidden_sizes: Width of each hidden layer.
            dropout: Fraction of hidden values dropped during training.
            learning_rate: Step size of the optimizer.
            weight_decay: Strength of the regularization.
            batch_size: Rows per training step.
            max_epochs: Maximum number of passes over the training rows.
            patience: Epochs without improvement before training stops.
            validation_fraction: Part of the training rows used for early stopping.
            split_strategy: The project's split strategy.
            seed: Random seed.
            device: `auto`, `cpu`, `mps` or `cuda`.
        """
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.split_strategy = split_strategy
        self.seed = seed
        self.device = device

    def fit(self, X: Any, y: Any, split_values: pd.Series | None = None) -> Self:  # noqa: N803
        """Train with early stopping on rows held out from the training data.

        Args:
            X: Preprocessed training features.
            y: Target values.
            split_values: Group or time of each row, unless the strategy is random.

        Returns:
            The fitted estimator.
        """
        seed_everything(self.seed)
        device = choose_device(self.device)
        features = np.asarray(X, dtype=np.float32)
        labels = np.asarray(y)
        fit_rows, validation_rows = holdout_indices(
            self.split_strategy,
            pd.Series(labels),
            split_values,
            test_size=self.validation_fraction,
            seed=self.seed,
        )
{% if cookiecutter.task == "classification" %}
        self.classes_, codes = np.unique(labels, return_inverse=True)
        n_outputs = len(self.classes_)
        targets = torch.as_tensor(codes, dtype=torch.long)
        loss_function: nn.Module = nn.CrossEntropyLoss()
{% else %}
        values = labels.astype(np.float64)
        self.target_mean_ = float(values[fit_rows].mean())
        self.target_scale_ = float(values[fit_rows].std()) or 1.0
        n_outputs = 1
        scaled = (values - self.target_mean_) / self.target_scale_
        targets = torch.as_tensor(scaled, dtype=torch.float32).unsqueeze(1)
        loss_function: nn.Module = nn.MSELoss()
{% endif %}
        inputs = torch.as_tensor(features)
        self.n_features_in_ = features.shape[1]
        self.n_outputs_ = n_outputs
        network = TabularNetwork(**self.architecture()).to(device)
        self._train(
            network,
            loss_function,
            (inputs[fit_rows].to(device), targets[fit_rows].to(device)),
            (inputs[validation_rows].to(device), targets[validation_rows].to(device)),
        )
        self.device_ = device.type
        # Predict on the CPU, so a reloaded model gives the same results.
        self.network_ = network.cpu().eval()
        return self

    def _train(
        self,
        network: TabularNetwork,
        loss_function: nn.Module,
        training: tuple[Tensor, Tensor],
        validation: tuple[Tensor, Tensor],
    ) -> None:
        optimizer = torch.optim.AdamW(
            network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        shuffler = torch.Generator().manual_seed(self.seed)
        inputs, targets = training
        best_loss, best_state, waited = float("inf"), copy.deepcopy(network.state_dict()), 0
        for epoch in range(self.max_epochs):
            network.train()
            for rows in torch.randperm(len(inputs), generator=shuffler).split(self.batch_size):
                chosen = rows.to(inputs.device)
                optimizer.zero_grad()
                loss_function(network(inputs[chosen]), targets[chosen]).backward()
                optimizer.step()
            network.eval()
            with torch.no_grad():
                loss = float(loss_function(network(validation[0]), validation[1]))
            self.n_epochs_ = epoch + 1
            if loss < best_loss:
                best_loss, best_state, waited = loss, copy.deepcopy(network.state_dict()), 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
        network.load_state_dict(best_state)

    def _outputs(self, X: Any) -> Tensor:  # noqa: N803
        with torch.no_grad():
            outputs: Tensor = self.network_(torch.as_tensor(np.asarray(X, dtype=np.float32)))
        return outputs.double()

{% if cookiecutter.task == "classification" %}
    def predict_proba(self, X: Any) -> np.ndarray:  # noqa: N803
        """Predict the probability of every class.

        Args:
            X: Preprocessed features.

        Returns:
            One row per example and one column per class.
        """
        return np.asarray(self._outputs(X).softmax(dim=1).numpy())

    def predict(self, X: Any) -> np.ndarray:  # noqa: N803
        """Predict the most likely class.

        Args:
            X: Preprocessed features.

        Returns:
            One label per example.
        """
        return np.asarray(self.classes_[self.predict_proba(X).argmax(axis=1)])
{% else %}
    def predict(self, X: Any) -> np.ndarray:  # noqa: N803
        """Predict the target value.

        Args:
            X: Preprocessed features.

        Returns:
            One value per example.
        """
        scaled = self._outputs(X).squeeze(1).numpy()
        return np.asarray(scaled * self.target_scale_ + self.target_mean_)
{% endif %}

    def architecture(self) -> dict[str, Any]:
        """Collect the constructor arguments of `TabularNetwork`.

        Returns:
            Arguments that can be stored as JSON.
        """
        return {
            "n_inputs": self.n_features_in_,
            "n_outputs": self.n_outputs_,
            "hidden_sizes": list(self.hidden_sizes),
            "dropout": self.dropout,
        }

    def save(self, folder: Path) -> None:
        """Write the weights and everything needed to rebuild the network.

        Args:
            folder: Existing model folder.
        """
        torch.save(self.network_.state_dict(), folder / "network.pt")
        write_json(
            folder / "architecture.json",
            {
                "architecture": self.architecture(),
                "settings": {**self.get_params(), "hidden_sizes": list(self.hidden_sizes)},
{% if cookiecutter.task == "classification" %}
                "classes": self.classes_.tolist(),
{% else %}
                "target_mean": self.target_mean_,
                "target_scale": self.target_scale_,
{% endif %}
                "device": self.device_,
            },
        )

    @classmethod
    def load(cls, folder: Path) -> Self:
        """Rebuild an estimator on the CPU, wherever it was trained.

        Args:
            folder: Model folder.

        Returns:
            The fitted estimator.
        """
        content = read_json(folder / "architecture.json")
        estimator = cls(**content["settings"])
        estimator.n_features_in_ = content["architecture"]["n_inputs"]
        estimator.n_outputs_ = content["architecture"]["n_outputs"]
{% if cookiecutter.task == "classification" %}
        estimator.classes_ = np.asarray(content["classes"])
{% else %}
        estimator.target_mean_ = content["target_mean"]
        estimator.target_scale_ = content["target_scale"]
{% endif %}
        estimator.device_ = content["device"]
        network = TabularNetwork(**content["architecture"])
        weights = torch.load(folder / "network.pt", map_location="cpu", weights_only=True)
        network.load_state_dict(weights)
        estimator.network_ = network.eval()
        return estimator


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
