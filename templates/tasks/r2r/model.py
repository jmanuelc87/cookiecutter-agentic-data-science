{% set pretrained = cookiecutter.__r2r_pair in ["T2T", "I2T", "A2T", "T2I"] %}
"""The model that turns inputs into outputs: `fit`, `generate`, `save` and `load`."""

import hashlib
import json
import logging
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .. import config as project
from ..config import TrainingConfig, read_json, write_json
from ..dataset import values
from .network import Network
{% if pretrained %}
from .pretrained import PretrainedNetwork
{% endif %}

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
# The model uses a moving average of the weights, which is better than the last ones.
AVERAGE = 0.99
# Judges the current model on validation inputs. Higher is always better.
Score = Callable[[Callable[[list[Any]], list[Any]]], float]


class TrainingError(RuntimeError):
    """Training cannot continue; the message explains why."""


{% include "common/network_device.py" %}


class R2RModel:
    """Learns from pairs of inputs and outputs."""

    def __init__(self, config: TrainingConfig, device: torch.device | None = None) -> None:
        """Create a model that is not trained yet.

        Args:
            config: Training settings. They are saved with the model.
            device: Where to run; chosen from the settings if missing.
        """
        self.config = config
        self.device = device or choose_device(config.device)
        self.trained_on = self.device.type
        self.history: list[dict[str, float]] = []
        self.best: dict[str, float] = {}
        seed_everything(config.seed)
{% if pretrained %}
        self.network: Network | PretrainedNetwork
        if config.model.source == "pretrained":
            self.network = PretrainedNetwork(config).to(self.device)
        else:
            self.network = Network(config).to(self.device)
{% else %}
        self.network = Network(config).to(self.device)
{% endif %}

    def trained_weights(self) -> dict[str, Tensor]:
        """List the weights that training changes.

        Returns:
            Weights by name.
        """
        return {name: w for name, w in self.network.named_parameters() if w.requires_grad}

    def count_parameters(self) -> tuple[int, int]:
        """Count the weights.

        Returns:
            Trainable weights and all weights.
        """
        trainable = sum(weight.numel() for weight in self.trained_weights().values())
        return trainable, sum(weight.numel() for weight in self.network.parameters())

    def fit(self, train: pd.DataFrame, score: Score) -> Self:
        """Train, and keep the checkpoint whose generated outputs are best.

        Args:
            train: Training pairs.
            score: Scores generated validation outputs. The loss alone would not show whether
                outputs are good.

        Returns:
            The trained model.
        """
        settings, device = self.config.training, self.device
        trainable, total = self.count_parameters()
        logger.info("trainable parameters: %s of %s", f"{trainable:,}", f"{total:,}")
        logger.info("training pairs: %s, steps: %s, device: %s", len(train), settings.steps, device)
        inputs, outputs = values(train, "input"), values(train, "output")
        # On a CPU, the same seed then gives exactly the same model.
        torch.use_deterministic_algorithms(device.type == "cpu", warn_only=True)
        weights = self.trained_weights()
        optimizer = torch.optim.AdamW(
            weights.values(), lr=settings.learning_rate, weight_decay=settings.weight_decay
        )
        mixed = settings.precision == "mixed" and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=mixed)
        average = {name: weight.detach().clone() for name, weight in weights.items()}
        best: dict[str, Any] = {"score": -math.inf, "step": 0, "weights": {}}
        step, total_loss = 0, 0.0

        checkpoint = project.CHECKPOINT_FOLDER / f"{self._digest(train)}.pt"
        if settings.resume and checkpoint.exists():
            saved = torch.load(checkpoint, map_location=device, weights_only=True)
            self._set_weights(saved["weights"])
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            average, best, step = saved["average"], saved["best"], saved["step"]
            self.history = saved["history"]
            logger.info("continuing an interrupted training run after step %d", step)

        while step < settings.steps:
            # Seeding every step gives the same result with and without an interruption.
            torch.manual_seed(self.config.seed + step)
            rows = np.random.default_rng([self.config.seed, step])
            for group in optimizer.param_groups:
                group["lr"] = settings.learning_rate * self._schedule(step)
            self.network.train()
            optimizer.zero_grad()
            for _ in range(settings.gradient_accumulation):
                chosen = rows.integers(len(train), size=settings.batch_size)
                with torch.autocast(device.type, enabled=mixed):
                    loss = self.network.loss(
                        [inputs[i] for i in chosen], [outputs[i] for i in chosen]
                    )
                if not torch.isfinite(loss):
                    raise TrainingError(
                        f"the loss is not a number at step {step + 1}, so training stopped. Try a "
                        "lower learning_rate or precision: full in configs/training.yaml"
                    )
                scaler.scale(loss / settings.gradient_accumulation).backward()
                total_loss += float(loss.detach()) / settings.gradient_accumulation
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(weights.values(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            with torch.no_grad():
                share = 1 - min(AVERAGE, step / (step + 9))
                for name, weight in weights.items():
                    average[name].lerp_(weight, share)
            if step % settings.checkpoint_interval == 0 or step == settings.steps:
                current = {name: weight.detach().clone() for name, weight in weights.items()}
                self._set_weights(average)
                value = score(lambda given: self.generate(given, seed=self.config.seed))
                since = (step - 1) % settings.checkpoint_interval + 1
                self.history.append({"step": step, "loss": total_loss / since, "score": value})
                logger.info(
                    "step %d: loss %.4f, validation score %.4f", step, total_loss / since, value
                )
                total_loss = 0.0
                # Of two equal scores, the later one has seen more training pairs.
                if value >= best["score"]:
                    kept = {name: weight.clone() for name, weight in average.items()}
                    best = {"score": value, "step": step, "weights": kept}
                self._set_weights(current)
                if settings.resume:
                    self._save_checkpoint(
                        checkpoint,
                        {
                            "weights": current,
                            "average": average,
                            "optimizer": optimizer.state_dict(),
                            "scaler": scaler.state_dict(),
                            "best": best,
                            "step": step,
                            "history": self.history,
                        },
                    )
        self._set_weights(best["weights"])
        self.best = {"score": best["score"], "step": best["step"]}
        checkpoint.unlink(missing_ok=True)
        return self

    def _schedule(self, step: int) -> float:
        """Start with small steps, then use smaller and smaller ones until the end."""
        steps = self.config.training.steps
        start = min(1.0, (step + 1) / max(1, min(50, steps // 10)))
        return start * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * step / steps)))

    def _set_weights(self, new: dict[str, Tensor]) -> None:
        with torch.no_grad():
            for name, weight in self.trained_weights().items():
                weight.copy_(new[name])

    def _digest(self, train: pd.DataFrame) -> str:
        """Name the checkpoint after settings and data, so that a run never continues another."""
        settings = self.config.model_dump()
        # These do not change the result.
        del settings["training"]["resume"], settings["register_candidate"], settings["data"]
        digest = hashlib.sha256(json.dumps([settings, torch.__version__], sort_keys=True).encode())
        for column in ("input_sha256", "output_sha256"):
            digest.update("\0".join(map(str, train[column])).encode())
        return digest.hexdigest()[:32]

    def _save_checkpoint(self, checkpoint: Path, content: dict[str, Any]) -> None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        # Renaming is atomic, so an interruption never leaves half a file.
        unfinished = checkpoint.with_suffix(".tmp")
        torch.save(content, unfinished)
        unfinished.replace(checkpoint)

    def generate(self, inputs: list[Any], *, seed: int) -> list[Any]:
        """Create one output for each input.

        Args:
            inputs: Results of `load` of the input kind.
            seed: Random seed. The same seed, inputs and device give the same outputs.

        Returns:
            Texts, colors or sounds.
        """
        self.network.eval()
        generator, size = torch.Generator().manual_seed(seed), self.config.generation.batch_size
        with torch.no_grad():
            return [
                output
                for start in range(0, len(inputs), size)
                for output in self.network.generate(inputs[start : start + size], generator)
            ]

    def save(self, folder: Path, metadata: dict[str, Any]) -> None:
        """Write the model{% if pretrained %}. Of a pretrained model, only the trained part is saved{% endif %}.

        Args:
            folder: Destination; earlier files are replaced.
            metadata: Origin of the model.
        """
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.iterdir():
            old.unlink()
        weights = {name: weight.detach().cpu() for name, weight in self.trained_weights().items()}
        torch.save(weights, folder / "weights.pt")
        content = {
            "format_version": FORMAT_VERSION,
            "trained_on": self.trained_on,
            "best_checkpoint": self.best,
            "config": self.config.model_dump(),
{% if pretrained %}
            # Only the trained weights are saved, so a pretrained base model is named here.
            "base_model": self.network.describe()
            if isinstance(self.network, PretrainedNetwork)
            else None,
{% endif %}
        }
        write_json(folder / "metadata.json", {**content, **metadata})

    @classmethod
    def load(cls, folder: Path, device: torch.device | None = None) -> Self:
        """Load a saved model, wherever it was trained.

        Args:
            folder: Model folder.
            device: Where to run; the CPU if missing.

        Returns:
            The trained model.
        """
        content = read_json(folder / "metadata.json")
        if content["format_version"] != FORMAT_VERSION:
            raise ValueError(
                "the model was saved by another version of this project; train it again"
            )
        model = cls(TrainingConfig.model_validate(content["config"]), device or torch.device("cpu"))
        saved = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        model._set_weights(saved)
        model.trained_on, model.best = content["trained_on"], content["best_checkpoint"]
        return model
