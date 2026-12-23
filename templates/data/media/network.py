{% set task = cookiecutter.task %}
{% set supervised = task in ["classification", "regression"] %}
{% set name = {"anomaly_detection": "AutoencoderDetector", "clustering": "SampleEmbedder"}.get(task, "SampleEstimator") %}
"""The neural network, its training loop and its scikit-learn interface."""

import argparse
import copy
import hashlib
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
{% if task == "classification" %}
from sklearn.base import BaseEstimator, ClassifierMixin
{% elif task == "regression" %}
from sklearn.base import BaseEstimator, RegressorMixin
{% elif task == "clustering" %}
from sklearn.base import BaseEstimator, TransformerMixin
{% else %}
from sklearn.base import BaseEstimator
{% endif %}
from torch import Tensor, nn
{% if task == "classification" %}
from torch.nn import functional
{% endif %}
from torch.utils.data import DataLoader, Dataset

from .. import config
from ..config import read_json, write_json
from ..evaluation import holdout_indices
from . import pretrained as pretrained_models
from .encoder import Batch, Inputs{% if not supervised %}, SampleDecoder{% endif %}, SampleEncoder

logger = logging.getLogger(__name__)


{% include "common/network_device.py" %}


class VectorInputs:
    """Scale embeddings of a pretrained model, which are inputs of a small network."""

    def __init__(self) -> None:
        """Start without scaling."""
        self.mean = np.zeros(1)
        self.spread = np.ones(1)

    def fit(self, values: np.ndarray) -> Self:
        """Compute the average and the spread of each column.

        Args:
            values: Embeddings of the training rows.

        Returns:
            The fitted object.
        """
        return self.restore({"mean": values.mean(axis=0), "spread": values.std(axis=0) + 1e-6})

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
        # The same precision before and after saving gives the same predictions.
        self.mean = np.asarray(state["mean"], dtype=float)
        self.spread = np.asarray(state["spread"], dtype=float)
        return self

    def parts(self, value: np.ndarray) -> list[np.ndarray]:
        """Scale one embedding.

        Args:
            value: Embedding.

        Returns:
            One array.
        """
        return [((value - self.mean) / self.spread).astype(np.float32)]

    def training_part(self, value: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Scale one embedding, without any augmentation.

        Args:
            value: Embedding.
            rng: Not used.

        Returns:
            One array.
        """
        return self.parts(value)[0]

    def collate(self, parts: list[np.ndarray]) -> Batch:
        """Join embeddings.

        Args:
            parts: Results of `parts` or `training_part`.

        Returns:
            One tensor.
        """
        return {"values": torch.from_numpy(np.stack(parts))}

    @property
    def shape(self) -> list[int]:
        """Number of columns."""
        return [len(self.mean)]


{% if supervised %}
class SampleNetwork(nn.Module):
    """An encoder and an output layer."""

    def __init__(
        self, encoder: nn.Module | None, embedding_size: int, n_outputs: int, dropout: float
    ) -> None:
        """Combine the layers.

        Args:
            encoder: Turns a batch into embeddings. None if the batch already has embeddings.
            embedding_size: Size of the embeddings.
            n_outputs: Number of values predicted for each sample.
            dropout: Fraction of the embedding dropped during training.
        """
        super().__init__()
        self.encoder = encoder
        layers: list[nn.Module] = [nn.Dropout(dropout), nn.Linear(embedding_size, n_outputs)]
        if isinstance(encoder, SampleEncoder):
            # Embeddings of pretrained models can be negative, so nothing cuts those off.
            layers.insert(0, nn.ReLU())
        self.head = nn.Sequential(*layers)

    def forward(self, batch: Batch) -> Tensor:
        """Compute the raw outputs.

        Args:
            batch: Result of `collate`.

        Returns:
            One row for each part of a sample.
        """
        embeddings = batch["values"] if self.encoder is None else self.encoder(batch)
        outputs: Tensor = self.head(embeddings)
        return outputs
{% else %}
class VectorEncoder(nn.Module):
    """Reduce embeddings of a pretrained model to fewer values."""

    def __init__(self, shape: list[int], *, width: int, embedding_size: int) -> None:
        """Create the layer.

        Args:
            shape: `VectorInputs.shape`.
            width: Not used.
            embedding_size: Size of the result.
        """
        super().__init__()
        self.output = nn.Linear(shape[0], embedding_size)

    def forward(self, batch: Batch) -> Tensor:
        """Reduce embeddings.

        Args:
            batch: Result of `VectorInputs.collate`.

        Returns:
            One row for each sample.
        """
        result: Tensor = self.output(batch["values"])
        return result


class VectorDecoder(nn.Module):
    """Reproduce embeddings from the values of `VectorEncoder`."""

    def __init__(self, shape: list[int], *, width: int, embedding_size: int) -> None:
        """Create the layer.

        Args:
            shape: `VectorInputs.shape`.
            width: Not used.
            embedding_size: Size of the reduced values.
        """
        super().__init__()
        self.output = nn.Linear(embedding_size, shape[0])

    def errors(self, embeddings: Tensor, batch: Batch) -> Tensor:
        """Compare the reproduced values with the actual values.

        Args:
            embeddings: Result of `VectorEncoder`.
            batch: What the encoder has read.

        Returns:
            Mean squared error of each row.
        """
        return (self.output(embeddings) - batch["values"]).square().mean(dim=1)


class Autoencoder(nn.Module):
    """Reduce samples to a few values and reproduce them{% if cookiecutter.task == "anomaly_detection" %}. Unusual samples have large errors{% endif %}."""

    def __init__(self, encoder: nn.Module, decoder: SampleDecoder | VectorDecoder) -> None:
        """Combine the layers.

        Args:
            encoder: Turns a batch into embeddings.
            decoder: Compares what the embeddings reproduce with the batch.
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, batch: Batch) -> Tensor:
        """Compute the reconstruction errors.

        Args:
            batch: Result of `collate`.

        Returns:
            One row and one column for each part of a sample.
        """
        return self.decoder.errors(self.encoder(batch), batch).unsqueeze(1)
{% endif %}


class TrainingSamples(Dataset[Any]):
    """Training samples with augmentation. The same seed, epoch and row always give the same part."""

    def __init__(self, inputs: Any, values: Any, targets: np.ndarray, seed: int) -> None:
        """Keep references to the training rows.

        Args:
            inputs: Prepares the samples.
            values: Paths, texts or embeddings.
            targets: What the network learns, one entry for each value.
            seed: Random seed.
        """
        self.inputs, self.values, self.targets = inputs, values, targets
        self.seed, self.epoch = seed, 0

    def __len__(self) -> int:
        """Count the samples."""
        return len(self.values)

    def __getitem__(self, row: int) -> tuple[Any, Any]:
        """Prepare one sample."""
        rng = np.random.default_rng([self.seed, self.epoch, row])
        return self.inputs.training_part(self.values[row], rng), self.targets[row]

    def collate(self, rows: list[tuple[Any, Any]]) -> tuple[Batch, Tensor]:
        """Join samples.

        Args:
            rows: Results of `__getitem__`.

        Returns:
            The batch and its targets.
        """
        parts, targets = zip(*rows, strict=True)
        return self.inputs.collate(list(parts)), torch.as_tensor(np.array(targets))


def _to_device(batch: Batch, device: torch.device) -> Batch:
    return {name: values.to(device) for name, values in batch.items()}


{% if task == "classification" %}
class SampleEstimator(ClassifierMixin, BaseEstimator):
    """Train a network on {{ {"image": "images", "text": "texts", "audio": "recordings"}[cookiecutter.data_type] }} through the scikit-learn estimator interface."""
{% elif task == "regression" %}
class SampleEstimator(RegressorMixin, BaseEstimator):
    """Train a network on {{ {"image": "images", "text": "texts", "audio": "recordings"}[cookiecutter.data_type] }} through the scikit-learn estimator interface."""
{% elif task == "anomaly_detection" %}
class AutoencoderDetector(BaseEstimator):
    """Train an autoencoder. Samples that it reproduces badly are unusual."""
{% else %}
class SampleEmbedder(TransformerMixin, BaseEstimator):
    """Turn samples into a few values, learned by an autoencoder or by a pretrained model."""
{% endif %}

    def __init__(
        self,
        *,
        width: int = 16,
        embedding_size: int = 32,
        dropout: float = 0.1,
        learning_rate: float = 0.003,
        weight_decay: float = 0.0001,
        batch_size: int = 32,
        max_epochs: int = 30,
        patience: int = 5,
        validation_fraction: float = 0.2,
        split_strategy: str = "random",
        preprocessing: dict[str, Any] | None = None,
        augmentation: dict[str, Any] | None = None,
        pretrained: dict[str, Any] | None = None,
        num_workers: int = 0,
        mixed_precision: bool = True,
        resume: bool = True,
        seed: int = 0,
        device: str = "auto",
    ) -> None:
        """Store the settings, as scikit-learn requires.

        Args:
            width: Size of the first layers.
            embedding_size: Number of values that describe a sample inside the network.
            dropout: Fraction of the embedding dropped during training.{% if not supervised %} Not used here.{% endif %}

            learning_rate: Step size of the optimizer for new layers.
            weight_decay: Strength of the regularization.
            batch_size: Samples per training step.
            max_epochs: Maximum number of passes over the training rows.
            patience: Epochs without improvement before training stops.
            validation_fraction: Part of the training rows used for early stopping.
            split_strategy: The project's split strategy.
            preprocessing: Fields of `PreprocessingConfig`.
            augmentation: Fields of `AugmentationConfig`.
            pretrained: Fields of `PretrainedConfig`, or None to train a new network.
            num_workers: Extra processes that load data.
            mixed_precision: Use fewer bits where possible, on CUDA only.
            resume: Continue an interrupted run with the same settings and data.
            seed: Random seed.
            device: `auto`, `cpu`, `mps` or `cuda`.
        """
        self.width = width
        self.embedding_size = embedding_size
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.split_strategy = split_strategy
        self.preprocessing = preprocessing
        self.augmentation = augmentation
        self.pretrained = pretrained
        self.num_workers = num_workers
        self.mixed_precision = mixed_precision
        self.resume = resume
        self.seed = seed
        self.device = device

{% if supervised %}
    def fit(self, X: Any, y: Any, split_values: pd.Series | None = None) -> Self:  # noqa: N803
{% else %}
    def fit(self, X: Any, y: Any = None, split_values: pd.Series | None = None) -> Self:  # noqa: N803
{% endif %}
        """Train with early stopping on rows held out from the training data.

        Args:
            X: One column with paths or texts.
            y: {{ "Target values." if supervised else "Not used." }}
            split_values: Group or time of each row, unless the strategy is random.

        Returns:
            The fitted estimator.
        """
        seed_everything(self.seed)
        device = choose_device(self.device)
        self.device_ = device.type
        self.n_features_in_ = 1
        self.n_epochs_ = 0
        values = self._load_pretrained(np.asarray(X, dtype=object)[:, 0], device)
{% if task == "clustering" %}
        if self.pretrained:
            # The embeddings are already useful, and without a target there is nothing to learn.
            return self
{% endif %}
{% if supervised %}
        labels = np.asarray(y)
{% else %}
        labels = np.zeros(len(values))
{% endif %}
        fit_rows, validation_rows = holdout_indices(
            self.split_strategy,
            pd.{{ "DataFrame" if task == "clustering" else "Series" }}(labels),
            split_values,
            test_size=self.validation_fraction,
            seed=self.seed,
        )
{% if task == "classification" %}
        self.classes_, targets = np.unique(labels, return_inverse=True)
        self.n_outputs_ = len(self.classes_)
{% elif task == "regression" %}
        numbers = labels.astype(np.float64)
        self.target_mean_ = float(numbers[fit_rows].mean())
        self.target_scale_ = float(numbers[fit_rows].std()) or 1.0
        self.n_outputs_ = 1
        targets = ((numbers - self.target_mean_) / self.target_scale_).astype(np.float32)[:, None]
{% else %}
        targets = labels.astype(np.float32)
{% endif %}
        self.inputs_ = self._make_inputs().fit(values[fit_rows])
        network = self._make_network().to(device)
        training = TrainingSamples(self.inputs_, values[fit_rows], targets[fit_rows], self.seed)
        validation = values[validation_rows], torch.as_tensor(targets[validation_rows])
        self._train(network, training, validation, device)
        # Predict on the CPU, so a reloaded model gives the same results.
        self.network_ = network.cpu().eval()
        return self

    def _load_pretrained(self, values: np.ndarray, device: torch.device) -> np.ndarray:
        """Replace samples by embeddings if only the output layer is trained."""
        self.frozen_ = None
        if not self.pretrained or self.pretrained["mode"] != "head":
            return values
        self.frozen_ = pretrained_models.FrozenEmbedder(
            self.pretrained, self.preprocessing or {}, self.batch_size
        )
        return self.frozen_.embed(values, device)

    def _make_inputs(self) -> Any:
        if self.frozen_ is not None:
            return VectorInputs()
{% if supervised %}
        if self.pretrained:
            return pretrained_models.PretrainedInputs(
                self.pretrained, self.preprocessing or {}, self.augmentation or {}
            )
{% endif %}
        return Inputs(self.preprocessing or {}, self.augmentation or {})

{% if supervised %}
    def _make_network(self, folder: Path | None = None) -> SampleNetwork:
        """Create the network. `folder` has the settings of a pretrained model that was saved."""
        if self.frozen_ is not None:
            return SampleNetwork(None, self.inputs_.shape[0], self.n_outputs_, self.dropout)
        if self.pretrained:
            encoder = pretrained_models.PretrainedEncoder(self.pretrained, folder)
            return SampleNetwork(encoder, encoder.embedding_size, self.n_outputs_, self.dropout)
        new = SampleEncoder(
            self.inputs_.shape, width=self.width, embedding_size=self.embedding_size
        )
        return SampleNetwork(new, self.embedding_size, self.n_outputs_, self.dropout)
{% else %}
    def _make_network(self) -> Autoencoder:
        sizes = {"width": self.width, "embedding_size": self.embedding_size}
        shape = self.inputs_.shape
        if self.frozen_ is not None:
            return Autoencoder(VectorEncoder(shape, **sizes), VectorDecoder(shape, **sizes))
        return Autoencoder(SampleEncoder(shape, **sizes), SampleDecoder(shape, **sizes))
{% endif %}

    def _loss(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Measure how wrong each output is."""
{% if task == "classification" %}
        return functional.cross_entropy(outputs, targets.long(), reduction="none")
{% elif task == "regression" %}
        return (outputs - targets).square().mean(dim=1)
{% else %}
        return outputs.squeeze(1)
{% endif %}

    def _optimizer(self, network: {{ "SampleNetwork" if supervised else "nn.Module" }}) -> torch.optim.Optimizer:
{% if supervised %}
        if self.pretrained and network.encoder is not None:
            groups = [
                {"params": network.encoder.parameters(), "lr": self.pretrained["learning_rate"]},
                {"params": network.head.parameters(), "lr": self.learning_rate},
            ]
            return torch.optim.AdamW(groups, weight_decay=self.weight_decay)
{% endif %}
        return torch.optim.AdamW(
            network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

    def _checkpoint(self, training: TrainingSamples, validation: Any) -> Path:
        """Name the checkpoint after the settings and data, so that a run never continues another."""
        digest = hashlib.sha256()
        settings = self.get_params()
        # These do not change the result.
        del settings["num_workers"], settings["resume"]
        digest.update(json.dumps([settings, torch.__version__], sort_keys=True).encode())
        digest.update(json.dumps(self.inputs_.state(), sort_keys=True).encode())
        for values in (training.values, validation[0]):
            for value in values:
                if isinstance(value, np.ndarray):
                    digest.update(value.tobytes())
                    continue
                digest.update(str(value).encode() + b"\0")
{% if cookiecutter.data_type != "text" %}
                facts = Path(value).stat()
                digest.update(f"{facts.st_size} {facts.st_mtime_ns}\0".encode())
{% endif %}
        digest.update(training.targets.tobytes() + validation[1].numpy().tobytes())
        return config.CHECKPOINT_FOLDER / f"{digest.hexdigest()[:32]}.pt"

    def _train(
        self,
        network: {{ "SampleNetwork" if supervised else "nn.Module" }},
        training: TrainingSamples,
        validation: tuple[np.ndarray, Tensor],
        device: torch.device,
    ) -> None:
        """Train, keep the weights of the best epoch, and save the state after each epoch."""
        # On a CPU, the same seed then gives exactly the same model.
        torch.use_deterministic_algorithms(device.type == "cpu", warn_only=True)
        optimizer = self._optimizer(network)
        mixed = self.mixed_precision and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=mixed)
        best: dict[str, Any] = {"loss": float("inf"), "weights": network.state_dict(), "waited": 0}
        best["weights"] = copy.deepcopy(best["weights"])
        checkpoint = self._checkpoint(training, validation)
        if self.resume and checkpoint.exists():
            saved = torch.load(checkpoint, map_location=device, weights_only=True)
            network.load_state_dict(saved["network"])
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            best, self.n_epochs_ = saved["best"], saved["epochs"]
            logger.info("continuing an interrupted training run after epoch %d", self.n_epochs_)
        while self.n_epochs_ < self.max_epochs and best["waited"] < self.patience:
            # Seeding every epoch gives the same result with and without an interruption.
            training.epoch = self.n_epochs_
            torch.manual_seed(self.seed + self.n_epochs_)
            loader = DataLoader(
                training,
                batch_size=self.batch_size,
                shuffle=True,
                generator=torch.Generator().manual_seed(self.seed + self.n_epochs_),
                num_workers=self.num_workers,
                collate_fn=training.collate,
            )
            network.train()
            for batch, targets in loader:
                optimizer.zero_grad()
                with torch.autocast(device.type, enabled=mixed):
                    outputs = network(_to_device(batch, device))
                    loss = self._loss(outputs, targets.to(device)).mean()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            network.eval()
            outputs = self._run(network, validation[0], device)
            validation_loss = float(self._loss(outputs, validation[1]).mean())
            self.n_epochs_ += 1
            if validation_loss < best["loss"]:
                weights = copy.deepcopy(network.state_dict())
                best = {"loss": validation_loss, "weights": weights, "waited": 0}
            else:
                best["waited"] += 1
            if self.resume:
                self._save_state(checkpoint, network, optimizer, scaler, best)
        network.load_state_dict(best["weights"])
        checkpoint.unlink(missing_ok=True)

    def _save_state(
        self,
        checkpoint: Path,
        network: nn.Module,
        optimizer: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler,
        best: dict[str, Any],
    ) -> None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        content = {
            "network": network.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "best": best,
            "epochs": self.n_epochs_,
        }
        # Renaming is atomic, so an interruption never leaves half a file.
        unfinished = checkpoint.with_suffix(".tmp")
        torch.save(content, unfinished)
        unfinished.replace(checkpoint)

    def _run(self, network: nn.Module, values: np.ndarray, device: torch.device) -> Tensor:
        """Compute the outputs on the CPU, without augmentation. Parts of a sample are averaged."""
        results = []
        for start in range(0, len(values), self.batch_size):
            by_sample = [self.inputs_.parts(v) for v in values[start : start + self.batch_size]]
            parts = [part for sample in by_sample for part in sample]
            batches = [
                self.inputs_.collate(parts[i : i + self.batch_size])
                for i in range(0, len(parts), self.batch_size)
            ]
            with torch.no_grad():
                outputs = torch.cat([network(_to_device(batch, device)) for batch in batches])
            sizes = [len(sample) for sample in by_sample]
            results += [group.mean(dim=0) for group in outputs.float().cpu().split(sizes)]
        return torch.stack(results)

    def _values(self, X: Any) -> np.ndarray:  # noqa: N803
        values = np.asarray(X, dtype=object)[:, 0]
        return values if self.frozen_ is None else self.frozen_.embed(values, torch.device("cpu"))

{% if task != "clustering" %}
    def _outputs(self, X: Any) -> Tensor:  # noqa: N803
        return self._run(self.network_, self._values(X), torch.device("cpu")).double()

{% endif %}
{% if task == "classification" %}
    def predict_proba(self, X: Any) -> np.ndarray:  # noqa: N803
        """Predict the probability of every class.

        Args:
            X: One column with paths or texts.

        Returns:
            One row per sample and one column per class.
        """
        return np.asarray(self._outputs(X).softmax(dim=1).numpy())

    def predict(self, X: Any) -> np.ndarray:  # noqa: N803
        """Predict the most likely class.

        Args:
            X: One column with paths or texts.

        Returns:
            One label per sample.
        """
        return np.asarray(self.classes_[self.predict_proba(X).argmax(axis=1)])
{% elif task == "regression" %}
    def predict(self, X: Any) -> np.ndarray:  # noqa: N803
        """Predict the target value.

        Args:
            X: One column with paths or texts.

        Returns:
            One value per sample.
        """
        scaled = self._outputs(X).squeeze(1).numpy()
        return np.asarray(scaled * self.target_scale_ + self.target_mean_)
{% elif task == "anomaly_detection" %}
    def score_samples(self, X: Any) -> np.ndarray:  # noqa: N803
        """Score samples in the scikit-learn direction: lower means more unusual.

        Args:
            X: One column with paths or texts.

        Returns:
            The negative reconstruction error of each sample.
        """
        return -np.asarray(self._outputs(X).squeeze(1).numpy())
{% else %}
    def transform(self, X: Any) -> np.ndarray:  # noqa: N803
        """Compute the embeddings.

        Args:
            X: One column with paths or texts.

        Returns:
            One row per sample.
        """
        values = self._values(X)
        if self.pretrained:
            return np.asarray(values, dtype=float)
        return np.asarray(self._run(self.network_.encoder, values, torch.device("cpu")).numpy())
{% endif %}

    def save(self, folder: Path) -> None:
        """Write the weights and everything needed to rebuild the network.

        Weights of a pretrained model that did not change are not copied, only its name.

        Args:
            folder: Existing model folder.
        """
        content: dict[str, Any] = {"settings": self.get_params(), "device": self.device_}
{% if task == "clustering" %}
        if not self.pretrained:
            content["inputs"] = self.inputs_.state()
            torch.save(self.network_.state_dict(), folder / "network.pt")
{% else %}
        content["inputs"] = self.inputs_.state()
{% if supervised %}
        content["n_outputs"] = self.n_outputs_
{% endif %}
{% if task == "classification" %}
        content["classes"] = self.classes_.tolist()
{% elif task == "regression" %}
        content |= {"target_mean": self.target_mean_, "target_scale": self.target_scale_}
{% endif %}
{% if supervised %}
        encoder = self.network_.encoder
        if isinstance(encoder, pretrained_models.PretrainedEncoder):
            self.inputs_.save(folder)
            encoder.save_config(folder)
{% endif %}
        torch.save(self.network_.state_dict(), folder / "network.pt")
{% endif %}
        write_json(folder / "network.json", content)

    @classmethod
    def load(cls, folder: Path) -> Self:
        """Rebuild an estimator on the CPU, wherever it was trained.

        Args:
            folder: Model folder.

        Returns:
            The fitted estimator.
        """
        content = read_json(folder / "network.json")
        estimator = cls(**content["settings"])
        estimator.device_ = content["device"]
        estimator.n_features_in_ = 1
        estimator.frozen_ = None
        if estimator.pretrained and estimator.pretrained["mode"] == "head":
            estimator.frozen_ = pretrained_models.FrozenEmbedder(
                estimator.pretrained, estimator.preprocessing or {}, estimator.batch_size
            )
{% if task == "clustering" %}
        if estimator.pretrained:
            return estimator
{% elif task == "classification" %}
        estimator.classes_ = np.asarray(content["classes"])
{% elif task == "regression" %}
        estimator.target_mean_ = content["target_mean"]
        estimator.target_scale_ = content["target_scale"]
{% endif %}
{% if supervised %}
        estimator.n_outputs_ = content["n_outputs"]
        if estimator.pretrained and estimator.frozen_ is None:
            estimator.inputs_ = pretrained_models.PretrainedInputs(
                estimator.pretrained, estimator.preprocessing or {}, {}, folder
            )
            network = estimator._make_network(folder)
        else:
            estimator.inputs_ = estimator._make_inputs().restore(content["inputs"])
            network = estimator._make_network()
{% else %}
        estimator.inputs_ = estimator._make_inputs().restore(content["inputs"])
        network = estimator._make_network()
{% endif %}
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
    layers = nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 36, 1))
    layers.to(device)
    optimizer = torch.optim.AdamW(layers.parameters())
    scaler = torch.amp.GradScaler("cuda")
    with torch.autocast("cuda"):
        loss = layers(torch.randn(16, 1, 8, 8, device=device)).square().mean()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    print(f"One training step with mixed precision worked (loss {loss.item():.4f}).")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["gpu-check"])
    parser.parse_args()
    raise SystemExit(gpu_check())
