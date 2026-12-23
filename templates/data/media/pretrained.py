{% set type = cookiecutter.data_type %}
{% set supervised = cookiecutter.task in ["classification", "regression"] %}
"""Pretrained models from Hugging Face: download with permission, then work offline.

`make fetch-model` is the only command that connects to Hugging Face. Everything else reads the
local copy and stops if it is missing. Only `safetensors` files are loaded, and never code.
"""

import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any{% if supervised %}, Self{% endif %}


import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download
from torch import Tensor, nn
from transformers import AutoConfig, {{ {"image": "AutoImageProcessor", "text": "AutoModel", "audio": "AutoFeatureExtractor"}[type] }}, {{ {"image": "AutoModel", "text": "AutoTokenizer", "audio": "AutoModel"}[type] }}

from .. import config{% if type != "text" %}, samples{% endif %}

from ..config import (
{% if supervised %}
    AugmentationConfig,
{% endif %}
    ModelConfig,
    Paths,
    PreprocessingConfig,
    load_training_config,
    read_json,
    write_json,
)
from .encoder import Batch{% if supervised and type != "text" %}, augment{% endif %}{% if type == "audio" %}, clip_starts{% endif %}


logger = logging.getLogger(__name__)

SOURCE = "source.json"
# Never connect to another machine, and never run code that comes with a model.
LOCAL: dict[str, Any] = {"local_files_only": True, "trust_remote_code": False}
# Weights and settings only: no code, and no formats that can run code when they are loaded.
WANTED = ("model*.safetensors", "*.json"{% if type == "text" %}, "*.txt", "tokenizer.model", "spiece.model"{% endif %})


def model_folder(settings: dict[str, Any]) -> Path:
    """Find the local copy of a model.

    Args:
        settings: Fields of `PretrainedConfig`.

    Returns:
        Its folder, which may not exist.
    """
    name = str(settings["model_id"]).replace("/", "--")
    return config.PRETRAINED_FOLDER / name / str(settings["revision"])


def require_model(settings: dict[str, Any]) -> Path:
    """Find the local copy of a model, or explain how to get it.

    Args:
        settings: Fields of `PretrainedConfig`.

    Returns:
        Its folder.
    """
    folder = model_folder(settings)
    if not (folder / SOURCE).exists():
        raise FileNotFoundError(
            f"the pretrained model {settings['model_id']} at commit {settings['revision']} is not "
            "on this machine. Ask a person to run `make fetch-model`"
        )
    return folder


def describe_model(model: ModelConfig) -> dict[str, Any] | None:
    """Collect the facts about the pretrained model for `reports/run.json`.

    Args:
        model: Model settings.

    Returns:
        ID, commit, license and mode, or None if the network is trained from scratch.
    """
    if model.source == "scratch":
        return None
    settings = model.pretrained.model_dump()
    source = read_json(require_model(settings) / SOURCE)
    names = ("model_id", "revision", "license")
    return {**{name: source[name] for name in names}, "mode": settings["mode"]}


class PretrainedInputs:
    """Prepare samples with the settings that belong to the pretrained model."""

    def __init__(
        self,
        pretrained: dict[str, Any],
        preprocessing: dict[str, Any],
{% if supervised %}
        augmentation: dict[str, Any],
{% endif %}
        folder: Path | None = None,
    ) -> None:
        """Load the settings of the model.

        Args:
            pretrained: Fields of `PretrainedConfig`.
            preprocessing: Fields of `PreprocessingConfig`. {{ {
              "image": "The model decides the size and scale.",
              "text": "The texts are already cleaned.",
              "audio": "The model decides the sample rate.",
            }[type] }}
{% if supervised %}
            augmentation: Fields of `AugmentationConfig`.
{% endif %}
            folder: Folder of a saved model, or None for the downloaded model.
        """
        source = folder or require_model(pretrained)
        self.preprocessing = PreprocessingConfig(**preprocessing)
{% if supervised %}
        self.augmentation = AugmentationConfig(**augmentation)
{% endif %}
        self.processor = {{ {"image": "AutoImageProcessor", "text": "AutoTokenizer", "audio": "AutoFeatureExtractor"}[type] }}.from_pretrained(source, **LOCAL)
{% if type == "text" %}
        # Some tokenizers do not know the limit of their model.
        settings = AutoConfig.from_pretrained(source, **LOCAL)
        limits = [self.processor.model_max_length, getattr(settings, "max_position_embeddings", 0)]
        self.maximum_tokens = min([limit for limit in limits if 0 < limit < 1_000_000] or [512])
{% elif type == "audio" %}
        self.sample_rate = int(self.processor.sampling_rate)
{% endif %}

{% if supervised %}
    def fit(self, values: np.ndarray) -> Self:
        """Learn nothing, because the pretrained model has all settings.

        Args:
            values: Training samples.

        Returns:
            The object itself.
        """
{% if type == "text" %}
        self.report_cut_off(values)
{% endif %}
        return self

    def state(self) -> dict[str, Any]:
        """Return an empty state. `save` writes the settings of the model."""
        return {}

    def save(self, folder: Path) -> None:
        """Write the settings of the model.

        Args:
            folder: Model folder.
        """
        self.processor.save_pretrained(folder)

{% endif %}
{% if type == "image" %}
    def parts(self, value: str) -> list[Any]:
        """Prepare one image for prediction.

        Args:
            value: Full path.

        Returns:
            One array.
        """
        settings = self.preprocessing.model_copy(update={"color_mode": "RGB"})
        image = samples.decode(samples.read_content(value), settings)
        content = self.processor(images=image, return_tensors="np")
        return [np.asarray(content["pixel_values"][0], dtype=np.float32)]

{% if supervised %}
    def training_part(self, value: str, rng: np.random.Generator) -> Any:
        """Prepare one image for training, with augmentation.

        Args:
            value: Full path.
            rng: Random generator.

        Returns:
            One array.
        """
        return augment(self.parts(value)[0], self.augmentation, rng)

{% endif %}
    def collate(self, parts: list[Any]) -> Batch:
        """Join arrays.

        Args:
            parts: Results of `parts`{% if supervised %} or `training_part`{% endif %}.

        Returns:
            One tensor, named as the model expects it.
        """
        return {"pixel_values": torch.from_numpy(np.stack(parts))}
{% elif type == "text" %}
    def report_cut_off(self, values: np.ndarray) -> int:
        """Report how many texts are longer than the model can read.

        Args:
            values: Texts.

        Returns:
            Number of texts whose end is cut off.
        """
        tokens = self.processor(list(values), truncation=False, verbose=False)["input_ids"]
        limit = self.maximum_tokens
        count = sum(len(numbers) > limit for numbers in tokens)
        if count:
            logger.warning("%d of %d texts are cut off after %d tokens", count, len(values), limit)
        return count

    def parts(self, value: str) -> list[Any]:
        """Prepare one text for prediction.

        Args:
            value: Cleaned text.

        Returns:
            The text, because the tokenizer works on whole batches.
        """
        return [value]

{% if supervised %}
    def training_part(self, value: str, rng: np.random.Generator) -> Any:
        """Prepare one text for training: hide some words.

        Args:
            value: Cleaned text.
            rng: Random generator.

        Returns:
            A changed text.
        """
        kept = [word for word in value.split() if rng.random() >= self.augmentation.word_dropout]
        return " ".join(kept) or value

{% endif %}
    def collate(self, parts: list[Any]) -> Batch:
        """Turn texts into tokens.

        Args:
            parts: Results of `parts`{% if supervised %} or `training_part`{% endif %}.

        Returns:
            Tensors, named as the model expects them.
        """
        content = self.processor(
            parts,
            padding=True,
            truncation=True,
            max_length=self.maximum_tokens,
            return_tensors="pt",
        )
        return dict(content)
{% else %}
    def _clips(self, value: str) -> tuple[np.ndarray, int]:
        signal = samples.load_signal(value, self.sample_rate, self.preprocessing.mono)
        length = int(self.preprocessing.clip_seconds * self.sample_rate)
        return np.pad(signal, (0, max(0, length - len(signal)))), length

    def parts(self, value: str) -> list[Any]:
        """Prepare one recording for prediction. Its clips are combined after the network.

        Args:
            value: Full path.

        Returns:
            One array for each clip.
        """
        signal, length = self._clips(value)
        starts = clip_starts(len(signal), length, self.preprocessing.long_files)
        return [signal[start : start + length] for start in starts]

{% if supervised %}
    def training_part(self, value: str, rng: np.random.Generator) -> Any:
        """Prepare one clip from a random position for training, with another volume.

        Args:
            value: Full path.
            rng: Random generator.

        Returns:
            One array.
        """
        signal, length = self._clips(value)
        start = int(rng.integers(0, len(signal) - length + 1))
        # The same function as for spectrograms gives the change in decibels.
        change = augment(np.zeros(1, dtype=np.float32), self.augmentation, rng)[0]
        return signal[start : start + length] * np.float32(10 ** (change / 20))

{% endif %}
    def collate(self, parts: list[Any]) -> Batch:
        """Join clips with the feature extractor of the model.

        Args:
            parts: Results of `parts`{% if supervised %} or `training_part`{% endif %}.

        Returns:
            Tensors, named as the model expects them.
        """
        content = self.processor(
            parts, sampling_rate=self.sample_rate, return_tensors="pt", padding=True
        )
        return dict(content)
{% endif %}


class PretrainedEncoder(nn.Module):
    """A pretrained model whose output is averaged into one embedding for each part of a sample."""

    def __init__(self, pretrained: dict[str, Any]{% if supervised %}, folder: Path | None = None{% endif %}) -> None:
        """Load the model.

        Args:
            pretrained: Fields of `PretrainedConfig`.
{% if supervised %}
            folder: Folder of a fine-tuned model whose weights are loaded later, or None to load
                the downloaded weights.
{% endif %}
        """
        super().__init__()
        source = {% if supervised %}folder or {% endif %}require_model(pretrained)
        settings = AutoConfig.from_pretrained(source, **LOCAL)
        if getattr(settings, "is_encoder_decoder", False):
            raise ValueError("this kind of model writes text; choose one that only encodes")
{% if supervised %}
        if folder:
            self.model = AutoModel.from_config(settings, trust_remote_code=False)
        else:
            self.model = AutoModel.from_pretrained(source, use_safetensors=True, **LOCAL)
{% else %}
        self.model = AutoModel.from_pretrained(source, use_safetensors=True, **LOCAL)
{% endif %}
        sizes = getattr(settings, "hidden_sizes", None)
        self.embedding_size = int(sizes[-1] if sizes else settings.hidden_size)

    def forward(self, batch: Batch) -> Tensor:
        """Compute one embedding for each part.

        Args:
            batch: Result of `PretrainedInputs.collate`.

        Returns:
            One row for each part.
        """
        hidden: Tensor = self.model(**batch).last_hidden_state
        if hidden.ndim == 4:
            return hidden.mean(dim=(2, 3))
        mask = batch.get("attention_mask")
        if mask is None or mask.shape != hidden.shape[:2]:
            return hidden.mean(dim=1)
        weights = mask.unsqueeze(2).to(hidden.dtype)
        return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
{% if supervised %}

    def save_config(self, folder: Path) -> None:
        """Write the structure of the model, without weights.

        Args:
            folder: Model folder.
        """
        self.model.config.save_pretrained(folder)
{% endif %}


class FrozenEmbedder:
    """Compute embeddings with a pretrained model that is never changed."""

    def __init__(
        self, pretrained: dict[str, Any], preprocessing: dict[str, Any], batch_size: int
    ) -> None:
        """Load the model.

        Args:
            pretrained: Fields of `PretrainedConfig`.
            preprocessing: Fields of `PreprocessingConfig`.
            batch_size: Parts for each step.
        """
        self.inputs = PretrainedInputs(pretrained, preprocessing{% if supervised %}, {}{% endif %})
        self.encoder = PretrainedEncoder(pretrained).eval()
        self.batch_size = batch_size

    def embed(self, values: np.ndarray, device: torch.device) -> np.ndarray:
        """Compute one embedding for each sample, the average over its parts.

        Args:
            values: Paths or texts.
            device: Where to compute.

        Returns:
            One row for each sample.
        """
{% if type == "text" %}
        self.inputs.report_cut_off(values)
{% endif %}
        self.encoder.to(device)
        results = []
        for value in values:
            parts = self.inputs.parts(value)
            with torch.no_grad():
                embeddings = [
                    self.encoder(
                        {
                            name: tensor.to(device)
                            for name, tensor in self.inputs.collate(
                                parts[start : start + self.batch_size]
                            ).items()
                        }
                    )
                    for start in range(0, len(parts), self.batch_size)
                ]
            results.append(torch.cat(embeddings).float().mean(dim=0).cpu().numpy())
        # Predict on the CPU, so a reloaded model gives the same results.
        self.encoder.cpu()
        return np.stack(results)


def fetch_model(settings: dict[str, Any], confirm: Callable[[str], bool]) -> Path | None:
    """Show a model and download it if a person agrees.

    Args:
        settings: Fields of `PretrainedConfig`.
        confirm: Shows a text and asks for permission.

    Returns:
        The local folder, or None if the person did not agree.
    """
    model_id, revision = settings["model_id"], settings["revision"]
    if not model_id or not revision:
        raise ValueError(
            "set model.pretrained.model_id and model.pretrained.revision in configs/training.yaml"
        )
    folder = model_folder(settings)
    if (folder / SOURCE).exists():
        print(f"{model_id} is already on this machine: {folder}")
        return folder
    info = HfApi().model_info(model_id, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise ValueError(f"{revision} is not a commit of {model_id}")
    files = [file for file in info.siblings or [] if _is_wanted(file.rfilename)]
    if not any(file.rfilename.endswith(".safetensors") for file in files):
        raise ValueError(f"{model_id} has no safetensors files at this commit, so it is not used")
    card = info.card_data.to_dict() if info.card_data else {}
    name = card.get("license_name") or card.get("license") or "unknown"
    size = sum(file.size or 0 for file in files)
    question = (
        f"Model:   {model_id}\nCommit:  {revision}\nSize:    {size / 1e6:.0f} MB\n"
        f"License: {name}\nPage:    https://huggingface.co/{model_id}/tree/{revision}\n"
        "Read the license and the model card first."
    )
    if not confirm(question):
        return None
    snapshot_download(
        model_id,
        revision=revision,
        local_dir=folder,
        allow_patterns=[file.rfilename for file in files],
    )
    write_json(
        folder / SOURCE,
        {"model_id": model_id, "revision": revision, "license": name, "size": size},
    )
    return folder


def _is_wanted(name: str) -> bool:
    return "/" not in name and any(Path(name).match(pattern) for pattern in WANTED)


def _ask_person(question: str) -> bool:
    print(question)
    if not sys.stdin.isatty():
        raise RuntimeError("a download needs a person: run `make fetch-model` in a terminal")
    return input("Download it? Type yes: ").strip().lower() == "yes"


def main() -> int:
    """Download the model named in `configs/training.yaml`.

    Returns:
        Process exit code.
    """
    settings = load_training_config(Paths()).model.pretrained.model_dump()
    try:
        folder = fetch_model(settings, _ask_person)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("Nothing was downloaded." if folder is None else f"The model is in {folder}")
    return 0 if folder else 1


if __name__ == "__main__":
    raise SystemExit(main())
