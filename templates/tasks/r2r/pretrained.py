{% set pair = cookiecutter.__r2r_pair %}
{% set auto = {"T2T": "AutoModelForCausalLM, AutoTokenizer", "I2T": "AutoModelForImageTextToText, AutoProcessor", "A2T": "AutoModelForSpeechSeq2Seq, AutoProcessor"} %}
{% set approach = {
  "T2T": "A language model writes the output after the input. Only a small adapter (LoRA) is trained.",
  "I2T": "An image-and-text model answers a question about the image. Only a small adapter (LoRA) is trained.",
  "A2T": "A speech recognition model writes the text. A small adapter (LoRA) or all weights are trained.",
  "T2I": "A Stable Diffusion model draws the image. Only a small adapter (LoRA) is trained.",
} %}
"""Pretrained models from Hugging Face: download with permission, then work offline.

{{ approach[pair] }}

`make fetch-model` is the only command that connects to Hugging Face. Everything else reads the
local copy and stops if it is missing. Only `safetensors` files are loaded, and never code.
"""

{% if pair == "T2I" %}
import logging
{% endif %}
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

{% if pair in ["T2I", "I2T"] %}
import numpy as np
{% endif %}
import torch
{% if pair == "T2I" %}
from diffusers import DDPMScheduler, StableDiffusionPipeline
{% endif %}
from huggingface_hub import HfApi, snapshot_download
from peft import LoraConfig
{% if pair == "I2T" %}
from PIL import Image
{% endif %}
from torch import Tensor, nn
{% if pair != "T2I" %}
from transformers import {{ auto[pair] }}
{% endif %}

from .. import config
from ..config import Paths, TrainingConfig, load_training_config, read_json, write_json
from ..resources import input_kind, output_kind

{% if pair == "T2I" %}
logger = logging.getLogger(__name__)

{% endif %}
SOURCE = "source.json"
{% if pair == "T2I" %}
# Never connect to another machine, and never load a format that can run code.
LOCAL: dict[str, Any] = {"local_files_only": True, "use_safetensors": True}
# Weights and settings of every part, including a safety checker. No code, and no half precision.
WANTED = ("diffusion_pytorch_model.safetensors", "model.safetensors", "*.json", "merges.txt")
# Share of the training texts that are hidden, which makes guidance possible.
WITHOUT_INPUT = 0.1
{% else %}
# Never connect to another machine, and never run code that comes with a model.
LOCAL: dict[str, Any] = {"local_files_only": True, "trust_remote_code": False}
# Weights and settings only: no code, and no formats that can run code when they are loaded.
WANTED = ("model*.safetensors", "*.json", "*.txt", "tokenizer.model", "spiece.model"{% if pair == "I2T" %}, "*.jinja"{% endif %})
# Marks symbols that the loss leaves out.
IGNORED = -100
{% endif %}


{% include "data/media/pretrained_local.py" %}


class PretrainedNetwork(nn.Module):
    """A pretrained model with the same methods as `Network`."""

    def __init__(self, settings: TrainingConfig) -> None:
        """Load the local copy and add the weights that will be trained.

        Args:
            settings: Training settings.
        """
        super().__init__()
        self.config, self.chosen = settings, settings.model.pretrained
        folder = require_model(self.chosen.model_dump())
        self.source = read_json(folder / SOURCE)
{% if pair == "T2I" %}
        kind = read_json(folder / "model_index.json")["_class_name"]
        limits = settings.preprocessing.output
        if kind != "StableDiffusionPipeline":
            raise ValueError(f"{kind} is not supported; choose a StableDiffusionPipeline model")
        if limits.height % 8 or limits.width % 8:
            raise ValueError("preprocessing.output needs a height and width that divide by 8")
        # A safety checker that comes with the model is loaded and stays on.
        self.pipeline = StableDiffusionPipeline.from_pretrained(folder, **LOCAL)
        self.pipeline.set_progress_bar_config(disable=True)
        # Naming the parts here moves all of them to the same device.
        self.parts = nn.ModuleList(
            part for part in self.pipeline.components.values() if isinstance(part, nn.Module)
        )
        self.parts.requires_grad_(False)
        self.noise = DDPMScheduler.from_config(self.pipeline.scheduler.config)
        layers = ["to_q", "to_k", "to_v", "to_out.0"]
        self.pipeline.unet.add_adapter(
            LoraConfig(r=self.chosen.rank, lora_alpha=self.chosen.rank, target_modules=layers)
        )
{% else %}
        load = {**LOCAL, "use_safetensors": True, "dtype": torch.float32}
{% if pair == "T2T" %}
        self.tokenizer = AutoTokenizer.from_pretrained(folder, **LOCAL)
        self.model = AutoModelForCausalLM.from_pretrained(folder, **load)
{% elif pair == "I2T" %}
        self.processor = AutoProcessor.from_pretrained(folder, **LOCAL)
        self.tokenizer = self.processor.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(folder, **load)
        if not self.processor.chat_template:
            raise ValueError(
                "this model has no chat template; choose one that follows instructions"
            )
{% else %}
        processor = AutoProcessor.from_pretrained(folder, **LOCAL)
        self.extractor, self.tokenizer = processor.feature_extractor, processor.tokenizer
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(folder, **load)
        self._check_settings()
{% endif %}
{% if pair != "A2T" %}
        if self.tokenizer.eos_token_id is None:
            raise ValueError("this model has no symbol for the end of a text")
        # Texts of a batch end at the same position, so that every output starts right after them.
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self._add_adapter()
{% else %}
        if self.chosen.mode == "lora":
            self._add_adapter()
{% endif %}

    def _add_adapter(self) -> None:
        """Freeze the model and add small layers next to its own."""
        self.model.requires_grad_(False)
        rank = self.chosen.rank
        self.model.add_adapter(LoraConfig(r=rank, lora_alpha=2 * rank, target_modules="all-linear"))
{% endif %}

    @property
    def device(self) -> torch.device:
        """Where the weights are."""
        return next(self.parameters()).device

    def describe(self) -> dict[str, Any]:
        """Collect the facts for the run record and the saved adapter.

        Returns:
            ID, commit and license of the base model, and what is trained.
        """
        facts = {name: self.source[name] for name in ("model_id", "revision", "license")}
        return {**facts, "mode": {% if pair == "A2T" %}self.chosen.mode{% else %}"lora"{% endif %}, "rank": self.chosen.rank}
{% if pair in ["T2T", "I2T"] %}

    def _prompts(self, inputs: list[Any]) -> dict[str, Tensor]:
        """Turn inputs into symbols, filled up on the left."""
{% if pair == "T2T" %}
        texts = [f"{self.chosen.prompt}{text}\n" for text in inputs]
        made = self.tokenizer(texts, padding=True, return_tensors="pt")
{% else %}
        question = [{"type": "text", "text": self.chosen.prompt}] if self.chosen.prompt else []
        chats = [
            [{"role": "user", "content": [{"type": "image", "image": picture}, *question]}]
            for picture in (
                Image.fromarray(np.moveaxis(colors, 0, 2).squeeze()).convert("RGB")
                for colors in inputs
            )
        ]
        made = self.processor.apply_chat_template(
            chats,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        )
{% endif %}
        return {name: value.to(self.device) for name, value in made.items()}

    def loss(self, inputs: list[Any], outputs: list[Any]) -> Tensor:
        """Compute the training loss of one batch: predict the output after the input.

        Args:
            inputs: Texts, or paths of files.
            outputs: Texts, or paths of files.

        Returns:
            One number.
        """
        limits = self.config.preprocessing
        given = self._prompts([input_kind.load(value, limits.input) for value in inputs])
        texts = [output_kind.load(value, limits.output) for value in outputs]
        answers = [
            [
                *self.tokenizer(text, add_special_tokens=False)["input_ids"],
                self.tokenizer.eos_token_id,
            ]
            for text in texts
        ]
        used, shape = given["attention_mask"].bool(), given["input_ids"].shape
        rows = [
            {"input_ids": answer, "attention_mask": [1] * len(answer), "labels": answer}
            for answer in answers
        ]
        filling = {"input_ids": self.tokenizer.pad_token_id, "labels": IGNORED}
        given["labels"] = torch.full(shape, IGNORED, device=self.device)
        # The answer follows its prompt, and the filling moves to the end of each row.
        for name, value in given.items():
            if value.shape == shape:
                parts = [
                    torch.cat([start[kept], start.new_tensor(row.get(name, [0] * len(answer)))])
                    for start, kept, row, answer in zip(value, used, rows, answers, strict=True)
                ]
                given[name] = nn.utils.rnn.pad_sequence(
                    parts, batch_first=True, padding_value=filling.get(name, 0)
                )
        loss: Tensor = self.model(**given).loss
        return loss

    def generate(self, inputs: list[Any], random: torch.Generator) -> list[Any]:
        """Create one text for each input of a batch.

        Args:
            inputs: What `load` returned.
            random: Random generator on the CPU.

        Returns:
            Texts.
        """
        given = self._prompts(inputs)
        made = self.model.generate(**given, **self._options(random))
        return self._read(made[:, given["input_ids"].shape[1] :])
{% endif %}
{% if pair == "A2T" %}

    def _check_settings(self) -> None:
        """Explain settings that do not fit the model, and prepare its language."""
        rate, language = self.config.preprocessing.input.sample_rate, self.chosen.language
        if rate != self.extractor.sampling_rate:
            raise ValueError(
                f"the model needs preprocessing.input.sample_rate: {self.extractor.sampling_rate}"
            )
        self.options: dict[str, Any] = {}
        if getattr(self.model.generation_config, "is_multilingual", False):
            if not language:
                raise ValueError(
                    "this model knows several languages; set model.pretrained.language, such as en"
                )
            self.tokenizer.set_prefix_tokens(language=language, task="transcribe")
            self.options = {"language": language, "task": "transcribe"}
        # The start symbols need some of the positions.
        positions = getattr(self.model.config, "max_target_positions", None) or 10_000
        self.longest = min(self.config.preprocessing.output.maximum_characters, positions - 8)

    def _features(self, sounds: list[Any]) -> dict[str, Tensor]:
        rate = self.extractor.sampling_rate
        made = self.extractor(sounds, sampling_rate=rate, return_tensors="pt")
        return {name: value.to(self.device) for name, value in made.items()}

    def loss(self, inputs: list[Any], outputs: list[Any]) -> Tensor:
        """Compute the training loss of one batch.

        Args:
            inputs: Paths of sounds.
            outputs: Texts, or paths of files.

        Returns:
            One number.
        """
        limits = self.config.preprocessing
        given = self._features([input_kind.load(value, limits.input) for value in inputs])
        texts = [output_kind.load(value, limits.output) for value in outputs]
        start = self.model.config.decoder_start_token_id
        rows = []
        for text in texts:
            symbols = self.tokenizer(text)["input_ids"]
            # The model adds the start symbol itself.
            symbols = symbols[1:] if symbols[0] == start else symbols
            if len(symbols) > self.longest:
                symbols = [*symbols[: self.longest], symbols[-1]]
            rows.append(torch.tensor(symbols))
        labels = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=IGNORED)
        loss: Tensor = self.model(**given, labels=labels.to(self.device)).loss
        return loss

    def generate(self, inputs: list[Any], random: torch.Generator) -> list[Any]:
        """Create one text for each sound of a batch.

        Args:
            inputs: What `load` returned.
            random: Random generator on the CPU.

        Returns:
            Texts.
        """
        made = self.model.generate(
            **self._features(inputs), **self.options, **self._options(random)
        )
        return self._read(made)
{% endif %}
{% if pair != "T2I" %}

    def _options(self, random: torch.Generator) -> dict[str, Any]:
        """Settings of the generation. The library uses the global random numbers of PyTorch."""
        torch.manual_seed(int(torch.randint(2**31, (1,), generator=random)))
        temperature = self.config.generation.temperature
        chance = (
            {"do_sample": True, "temperature": temperature} if temperature else {"do_sample": False}
        )
        longest = {% if pair == "A2T" %}self.longest{% else %}self.config.preprocessing.output.maximum_characters{% endif %}

        return {**chance, "max_new_tokens": longest, "pad_token_id": self.tokenizer.pad_token_id}

    def _read(self, symbols: Tensor) -> list[str]:
        longest = self.config.preprocessing.output.maximum_characters
        texts = self.tokenizer.batch_decode(symbols, skip_special_tokens=True)
        return [text.strip()[:longest] for text in texts]
{% else %}

    def _describe_texts(self, texts: list[Any]) -> Tensor:
        """Turn texts into the vectors that the image model reads."""
        tokenizer = self.pipeline.tokenizer
        symbols = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids
        vectors: Tensor = self.pipeline.text_encoder(symbols.to(self.device))[0]
        return vectors

    def loss(self, inputs: list[Any], outputs: list[Any]) -> Tensor:
        """Compute the training loss of one batch: predict the noise in noisy images.

        Args:
            inputs: Texts, or paths of files.
            outputs: Paths of images.

        Returns:
            One number.
        """
        limits, vae = self.config.preprocessing, self.pipeline.vae
        texts = [input_kind.load(value, limits.input) for value in inputs]
        texts = ["" if torch.rand(()) < WITHOUT_INPUT else text for text in texts]
        colors = np.stack([output_kind.load(value, limits.output) for value in outputs])
        images = torch.from_numpy(colors).to(self.device).float() / 127.5 - 1
        with torch.no_grad():
            vectors = self._describe_texts(texts)
            small = vae.encode(images.expand(-1, 3, -1, -1)).latent_dist.sample()
            small = small * vae.config.scaling_factor
        noise = torch.randn_like(small)
        steps = torch.randint(self.noise.config.num_train_timesteps, (len(small),)).to(self.device)
        noisy = self.noise.add_noise(small, noise, steps)
        found = self.pipeline.unet(noisy, steps, encoder_hidden_states=vectors).sample
        if self.noise.config.prediction_type == "v_prediction":
            noise = self.noise.get_velocity(small, noise, steps)
        return nn.functional.mse_loss(found.float(), noise.float())

    def generate(self, inputs: list[Any], random: torch.Generator) -> list[Any]:
        """Create one image for each text of a batch.

        Args:
            inputs: Texts.
            random: Random generator on the CPU.

        Returns:
            Colors from 0 to 255, by channel, row and column.
        """
        limits, settings = self.config.preprocessing.output, self.config.generation
        made = self.pipeline(
            inputs,
            height=limits.height,
            width=limits.width,
            num_inference_steps=settings.steps,
            guidance_scale=settings.guidance,
            generator=random,
        )
        if blocked := sum(made.nsfw_content_detected or []):
            logger.warning("the safety checker of the model blocked %d images", blocked)
        images = [np.asarray(image.convert(limits.color_mode)) for image in made.images]
        return [np.atleast_3d(image).transpose(2, 0, 1) for image in images]
{% endif %}


{% include "data/media/pretrained_download.py" %}
