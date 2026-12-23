{% set pair = cookiecutter.__r2r_pair %}
{% set output = cookiecutter.output_resource %}
"""Pretrained models, tested with a tiny random model. Nothing is downloaded."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
{% if pair == "T2I" %}
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from diffusers.pipelines.stable_diffusion import StableDiffusionSafetyChecker
{% endif %}
from tokenizers.pre_tokenizers import ByteLevel
from transformers import (
{% if pair == "T2T" %}
    GPT2Tokenizer,
    LlamaConfig,
    LlamaForCausalLM,
{% elif pair == "I2T" %}
    CLIPImageProcessor,
    CLIPVisionConfig,
    GPT2Tokenizer,
    LlamaConfig,
    LlavaConfig,
    LlavaForConditionalGeneration,
    LlavaProcessor,
{% elif pair == "A2T" %}
    GenerationConfig,
    WhisperConfig,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
{% else %}
    CLIPConfig,
    CLIPImageProcessor,
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTokenizer,
{% endif %}
)

from {{ cookiecutter.__module_name }}.config import TrainingConfig, write_json
from {{ cookiecutter.__module_name }}.dataset import load_contents, values
from {{ cookiecutter.__module_name }}.modeling import model, pretrained

REVISION = "0123456789abcdef0123456789abcdef01234567"
SETTINGS: dict[str, Any] = {"model_id": "example/tiny", "revision": REVISION, "rank": 2}
BYTES = {symbol: number for number, symbol in enumerate(sorted(ByteLevel.alphabet()))}


def save_tiny_model(folder: Path) -> None:
    """Write a model with random weights and a tokenizer that knows single bytes."""
{% if pair == "T2I" %}
    words = {**BYTES, **{f"{symbol}</w>": 256 + number for symbol, number in BYTES.items()}}
    words |= {"<|startoftext|>": 512, "<|endoftext|>": 513}
    tokenizer = CLIPTokenizer(vocab=words, merges=[], model_max_length=16)
    small: dict[str, Any] = {
        "hidden_size": 8,
        "intermediate_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
    }
    text = {**small, "vocab_size": 514, "max_position_embeddings": 16, "eos_token_id": 513}
    vision = {**small, "image_size": 8, "patch_size": 4}
    both = CLIPConfig(text_config=text, vision_config=vision, projection_dim=8)
    channels = {"block_out_channels": (8, 16), "layers_per_block": 1, "norm_num_groups": 4}
    down, up = ["DownEncoderBlock2D"] * 2, ["UpDecoderBlock2D"] * 2
    pipeline: Any = StableDiffusionPipeline(
        vae=AutoencoderKL(down_block_types=down, up_block_types=up, **channels),
        text_encoder=CLIPTextModel(CLIPTextConfig(**text)),
        tokenizer=tokenizer,
        unet=UNet2DConditionModel(
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            cross_attention_dim=8,
            attention_head_dim=2,
            **channels,
        ),
        scheduler=DDIMScheduler(steps_offset=1, clip_sample=False),
        safety_checker=StableDiffusionSafetyChecker(both),
        feature_extractor=CLIPImageProcessor(size={"shortest_edge": 8}, crop_size=8),
    )
    pipeline.save_pretrained(folder)
{% elif pair == "A2T" %}
    special = [
        "<|startoftranscript|>",
        "<|en|>",
        "<|translate|>",
        "<|transcribe|>",
        "<|notimestamps|>",
    ]
    words = {**BYTES, "<|endoftext|>": 256}
    tokenizer = WhisperTokenizer(vocab=words, merges=[], pad_token="<|endoftext|>")
    tokenizer.add_special_tokens({"additional_special_tokens": special})
    WhisperProcessor(WhisperFeatureExtractor(feature_size=16), tokenizer).save_pretrained(folder)
    small: dict[str, Any] = {"d_model": 8, "num_mel_bins": 16}
    for part in ("encoder", "decoder"):
        small |= {f"{part}_layers": 1, f"{part}_attention_heads": 2, f"{part}_ffn_dim": 8}
    small |= {"pad_token_id": 256, "bos_token_id": 256, "eos_token_id": 256}
    settings = WhisperConfig(**small, vocab_size=262, decoder_start_token_id=257)
    network = WhisperForConditionalGeneration(settings)
    # Facts about languages, as in the settings of a published model.
    network.generation_config = GenerationConfig(
        **{name: number for name, number in small.items() if name.endswith("_token_id")},
        decoder_start_token_id=257,
        no_timestamps_token_id=261,
        is_multilingual=True,
        lang_to_id={"<|en|>": 258},
        task_to_id={"translate": 259, "transcribe": 260},
    )
    network.save_pretrained(folder)
{% else %}
    tokenizer = GPT2Tokenizer(vocab={**BYTES, "<|endoftext|>": 256}, merges=[])
    small: dict[str, Any] = {
        "hidden_size": 8,
        "intermediate_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
    }
{% if pair == "T2T" %}
    tokenizer.save_pretrained(folder)
    settings = LlamaConfig(**small, vocab_size=257, bos_token_id=256, eos_token_id=256)
    LlamaForCausalLM(settings).save_pretrained(folder)
{% else %}
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    LlavaProcessor(
        CLIPImageProcessor(size={"shortest_edge": 8}, crop_size=8),
        tokenizer,
        patch_size=4,
        vision_feature_select_strategy="default",
        num_additional_image_tokens=1,
        chat_template="{{ '{% for m in messages %}{% for c in m.content %}' }}"
        "{{ "{{ '<image>' if c.type == 'image' else c.text }}{% endfor %}{% endfor %}" }}",
    ).save_pretrained(folder)
    text = LlamaConfig(**small, vocab_size=258, bos_token_id=256, eos_token_id=256)
    vision = CLIPVisionConfig(**small, image_size=8, patch_size=4)
    parts: dict[str, Any] = {"vision_config": vision, "text_config": text}
    settings = LlavaConfig(**parts, image_token_index=257, vision_feature_layer=-1)
    LlavaForConditionalGeneration(settings).save_pretrained(folder)
{% endif %}
{% endif %}


@pytest.fixture(scope="module")
def tiny_model() -> Path:
    """Write a tiny model where `make fetch-model` would put it."""
    folder = pretrained.model_folder(SETTINGS)
    torch.manual_seed(0)
    save_tiny_model(folder)
    write_json(
        folder / pretrained.SOURCE,
        {"model_id": "example/tiny", "revision": REVISION, "license": "example", "size": 1},
    )
    return folder


def configure(config: TrainingConfig, **changes: Any) -> TrainingConfig:
    content = config.model_dump()
    chosen = {**content["model"]["pretrained"], **SETTINGS{% if pair == "A2T" %}, "language": "en"{% endif %}, **changes}
    content["model"] |= {"source": "pretrained", "pretrained": chosen}
    return TrainingConfig.model_validate(content)


{% if pair == "A2T" %}
@pytest.mark.parametrize("mode", ["lora", "full"])
{% endif %}
def test_pretrained_model_learns_and_generates_offline(
{% if pair == "A2T" %}
    mode: str,
{% endif %}
    tiny_model: Path,
    frame: pd.DataFrame,
    training_config: TrainingConfig,
    tmp_path: Path,
) -> None:
    config, batch = configure(training_config{% if pair == "A2T" %}, mode=mode{% elif pair == "I2T" %}, prompt="What is it?"{% endif %}), frame.head(3)
    trained = model.R2RModel(config)
    names, (trainable, total) = list(trained.trained_weights()), trained.count_parameters()
{% if pair == "A2T" %}
    assert all("lora_" in name for name in names) == (mode == "lora")
{% else %}
    assert all("lora_" in name for name in names)
{% endif %}
{% if pair == "A2T" %}
    assert trainable > 0 and (trainable < total) == (mode == "lora")
{% else %}
    assert 0 < trainable < total
{% endif %}
    loss = trained.network.loss(values(batch, "input"), values(batch, "output"))
    assert torch.isfinite(loss) and loss > 0
    before = {name: weight.clone() for name, weight in trained.trained_weights().items()}
    trained.fit(frame, lambda generate: 0.0)
    assert any(not torch.equal(before[name], w) for name, w in trained.trained_weights().items())

    inputs = load_contents(batch, "input", config.preprocessing)
    made = trained.generate(inputs, seed=0)
    assert len(made) == 3
{% if output == "text" %}
    longest = config.preprocessing.output.maximum_characters
    assert all(isinstance(text, str) and len(text) <= longest for text in made)
{% else %}
    limits = config.preprocessing.output
    assert made[0].shape == (3, limits.height, limits.width) and made[0].dtype == np.uint8
{% endif %}
    trained.save(tmp_path / "saved", {})
    saved = torch.load(tmp_path / "saved" / "weights.pt", weights_only=True)
    assert sorted(saved) == sorted(names)
    copy = model.R2RModel.load(tmp_path / "saved")
    np.testing.assert_array_equal(copy.generate(inputs, seed=0), made)
{% if pair in ["T2T", "I2T"] %}


def test_the_loss_does_not_depend_on_the_other_rows(
    tiny_model: Path, frame: pd.DataFrame, training_config: TrainingConfig
) -> None:
    """Filling up shorter rows must not change what the model learns."""
    network = pretrained.PretrainedNetwork(configure(training_config)).eval()
    short, long = "cat", "a much longer sentence"
    given = values(frame.head(2), "input")
    with torch.no_grad():
        alone = [
            network.loss([one], [text]) for one, text in zip(given, (short, long), strict=True)
        ]
        together = network.loss(given, [short, long])
    sizes = torch.tensor([len(short) + 1, len(long) + 1])
    expected = (torch.stack(alone) * sizes).sum() / sizes.sum()
    assert torch.isclose(together, expected, atol=1e-4)
{% endif %}
{% if pair == "A2T" %}


def test_settings_that_do_not_fit_the_model_are_explained(
    tiny_model: Path, training_config: TrainingConfig
) -> None:
    with pytest.raises(ValueError, match=r"set model\.pretrained\.language"):
        pretrained.PretrainedNetwork(configure(training_config, language=None))
    content = configure(training_config).model_dump()
    content["preprocessing"]["input"]["sample_rate"] = 8000
    with pytest.raises(ValueError, match="sample_rate: 16000"):
        pretrained.PretrainedNetwork(TrainingConfig.model_validate(content))
{% endif %}
{% if pair == "T2I" %}


def test_the_safety_checker_stays_on(
    tiny_model: Path, training_config: TrainingConfig, caplog: pytest.LogCaptureFixture
) -> None:
    network = pretrained.PretrainedNetwork(configure(training_config))
    checker = network.pipeline.safety_checker
    assert isinstance(checker, StableDiffusionSafetyChecker)
    # A limit that every image passes, so all of them are blocked.
    checker.concept_embeds_weights.fill_(-9)
    with torch.no_grad():
        made = network.generate(["a red circle"], torch.Generator().manual_seed(0))
    assert made[0].max() == 0
    assert "blocked 1 images" in caplog.text
{% endif %}


def test_model_facts_are_recorded(tiny_model: Path, training_config: TrainingConfig) -> None:
    facts = pretrained.PretrainedNetwork(configure(training_config)).describe()
    assert facts == {
        "model_id": "example/tiny",
        "revision": REVISION,
        "license": "example",
        "mode": "lora",
        "rank": 2,
    }


def test_missing_models_are_explained() -> None:
    with pytest.raises(FileNotFoundError, match="make fetch-model"):
        pretrained.require_model(SETTINGS | {"model_id": "example/other"})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"revision": "main"}, "full commit hash"),
        ({"revision": None}, r"needs pretrained\.model_id"),
        ({"model_id": "../secret"}, "Hugging Face model ID"),
    ],
)
def test_unsafe_settings_are_rejected(
    changes: dict[str, Any], message: str, training_config: TrainingConfig
) -> None:
    with pytest.raises(ValueError, match=message):
        configure(training_config, **changes)


def test_download_needs_permission(monkeypatch: pytest.MonkeyPatch) -> None:
{% if pair == "T2I" %}
    wanted = ["unet/diffusion_pytorch_model.safetensors", "safety_checker/model.safetensors"]
    others = ["unet/diffusion_pytorch_model.bin", "v1.safetensors", "unet/code.py"]
{% else %}
    wanted, others = ["model.safetensors"], ["model.bin", "code.py", "other/model.safetensors"]
{% endif %}

    class File:
        def __init__(self, name: str) -> None:
            self.rfilename, self.size = name, 3_000_000

    class Info:
        sha = REVISION
        card_data = None
        siblings = [File(name) for name in (*wanted, *others)]  # noqa: RUF012

    class Api:
        def model_info(self, *arguments: Any, **options: Any) -> Info:
            return Info()

    downloads: list[Any] = []
    questions: list[str] = []
    monkeypatch.setattr(pretrained, "HfApi", Api)
    monkeypatch.setattr(pretrained, "snapshot_download", lambda *a, **k: downloads.append(k))
    settings = SETTINGS | {"model_id": "example/large"}

    def refuse(question: str) -> bool:
        questions.append(question)
        return False

    assert pretrained.fetch_model(settings, refuse) is None
    assert not downloads
    assert f"{3 * len(wanted)} MB" in questions[0] and "unknown" in questions[0]
    pretrained.fetch_model(settings, lambda question: True)
    assert downloads[0]["allow_patterns"] == wanted and downloads[0]["revision"] == REVISION
