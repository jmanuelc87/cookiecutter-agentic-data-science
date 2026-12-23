{% set type = cookiecutter.data_type %}
{% set decodes = cookiecutter.task in ["anomaly_detection", "clustering"] %}
import numpy as np
{% if type != "text" %}
import pytest
{% endif %}
{% if type != "text" or decodes %}
import torch
{% endif %}

from {{ cookiecutter.__module_name }}.config import AugmentationConfig{% if type != "text" %}, PreprocessingConfig{% endif %}

from {{ cookiecutter.__module_name }}.modeling import encoder

{% if type != "text" %}

{% endif %}
{% if type == "text" %}
TEXTS = np.array(["Un café 😀, por favor", "Un café solo", "un te"], dtype=object)


def test_words_that_occur_once_are_unknown() -> None:
    inputs = encoder.Inputs({}, {}).fit(TEXTS)
    assert set(inputs.vocabulary) == {"Un", "café"}
    [part] = inputs.parts("Un café nuevo")
    assert part.tolist() == [inputs.numbers["Un"], inputs.numbers["café"], inputs.UNKNOWN]
    assert inputs.parts("")[0].tolist() == [inputs.UNKNOWN]
    batch = inputs.collate([part, inputs.parts("solo")[0]])
    assert batch["tokens"][1].tolist() == [inputs.UNKNOWN, inputs.PADDING, inputs.PADDING]


def test_padding_does_not_change_the_result() -> None:
    inputs = encoder.Inputs({}, {}).fit(TEXTS)
    network = encoder.SampleEncoder(inputs.shape, width=4, embedding_size=3)
    [short], [long] = inputs.parts("café"), inputs.parts("Un café 😀, por favor")
    together, alone = network(inputs.collate([short, long]))[0], network(inputs.collate([short]))[0]
    np.testing.assert_allclose(together.detach(), alone.detach(), atol=1e-6)


def test_augmentation_hides_words() -> None:
    part = np.arange(2, 1002)
    hidden = encoder.augment(part, AugmentationConfig(word_dropout=0.2), np.random.default_rng(0))
    assert 100 < (hidden == encoder.Inputs.UNKNOWN).sum() < 300
    assert part.min() == 2
{% elif type == "image" %}
def test_augmentation_moves_images_without_changing_the_original() -> None:
    part = np.zeros((1, 20, 20), dtype=np.float32)
    part[0, 10, 10] = 1
    original = part.copy()
    settings = AugmentationConfig(shift=0.2, noise=0)
    moved = [encoder.augment(part, settings, np.random.default_rng(seed)) for seed in range(20)]
    positions = {tuple(np.argwhere(image[0])[0]) for image in moved}
    assert len(positions) > 5 and all(6 <= value <= 14 for place in positions for value in place)
    np.testing.assert_array_equal(part, original)


@pytest.mark.parametrize("size", [(32, 32), (17, 50)])
def test_networks_accept_every_size(size: tuple[int, int]) -> None:
    settings = PreprocessingConfig(height=size[0], width=size[1])
    shape = encoder.Inputs(settings.model_dump(), {}).shape
    batch = {"values": torch.zeros(2, *shape)}
    result = encoder.SampleEncoder(shape, width=4, embedding_size=3)(batch)
    assert result.shape == (2, 3)
{% if decodes %}
    errors = encoder.SampleDecoder(shape, width=4, embedding_size=3).errors(result, batch)
    assert errors.shape == (2,)
{% endif %}
{% else %}
@pytest.mark.parametrize(
    ("length", "long_files", "expected"),
    [
        (5, "segments", [0]),
        (10, "segments", [0]),
        (20, "segments", [0, 10]),
        (25, "segments", [0, 10, 15]),
        (25, "center", [7]),
    ],
)
def test_clips_cover_the_recording(length: int, long_files: str, expected: list[int]) -> None:
    assert encoder.clip_starts(length, 10, long_files) == expected


def test_augmentation_changes_the_volume() -> None:
    part = np.zeros((1, 4, 10), dtype=np.float32)
    settings = AugmentationConfig(gain_db=3, noise_db=0)
    changed = encoder.augment(part, settings, np.random.default_rng(0))
    assert np.ptp(changed) < 1e-5 and 0 < abs(changed.mean()) <= 3
    assert not part.any()


@pytest.mark.parametrize("seconds", [0.3, 1.0])
def test_networks_accept_every_clip_length(seconds: float) -> None:
    settings = PreprocessingConfig(clip_seconds=seconds)
    shape = encoder.Inputs(settings.model_dump(), {}).shape
    batch = {"values": torch.zeros(2, *shape)}
    result = encoder.SampleEncoder(shape, width=4, embedding_size=3)(batch)
    assert result.shape == (2, 3)
{% if decodes %}
    errors = encoder.SampleDecoder(shape, width=4, embedding_size=3).errors(result, batch)
    assert errors.shape == (2,)
{% endif %}
{% endif %}
{% if type == "text" and decodes %}


def test_perfect_predictions_have_no_error() -> None:
    decoder = encoder.SampleDecoder([5], width=1, embedding_size=5)
    torch.nn.init.eye_(decoder.output.weight)
    torch.nn.init.zeros_(decoder.output.bias)
    batch = {"tokens": torch.tensor([[2, 3, 0]])}
    good, bad = torch.tensor([[-50.0, -50, 9, 9, -50]]), torch.tensor([[9.0, 9, -50, -50, 9]])
    assert abs(decoder.errors(good, batch).item()) < 1e-5
    assert decoder.errors(bad, batch).item() > 1
{% endif %}
