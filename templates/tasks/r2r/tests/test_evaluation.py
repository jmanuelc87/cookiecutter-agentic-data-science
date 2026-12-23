{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
{% if output == "text" %}
from typing import Any

{% endif %}
import numpy as np
import pandas as pd
import pytest

from {{ cookiecutter.__module_name }} import evaluation
from {{ cookiecutter.__module_name }}.brief import Brief
from {{ cookiecutter.__module_name }}.config import Paths, TrainingConfig, read_json


@pytest.fixture
def samples(frame: pd.DataFrame, training_config: TrainingConfig) -> evaluation.Samples:
    limits = training_config.preprocessing
    return evaluation.choose_samples(frame, limits, number=12, seed=0)


def test_samples_are_fixed_and_keep_every_output(
    frame: pd.DataFrame, training_config: TrainingConfig
) -> None:
    limits = training_config.preprocessing
    twice = pd.concat([frame, frame.assign(pair_id="other")])
    first, second = (
        evaluation.choose_samples(rows, limits, number=6, seed=3) for rows in (twice, frame)
    )
    assert first.ids == second.ids and len(set(first.ids)) == 6
    assert {len(rights) for rights in first.references} == {2}


def test_right_outputs_have_the_best_scores(
    samples: evaluation.Samples, brief: Brief, training_config: TrainingConfig
) -> None:
    right = [rights[0] for rights in samples.references]
    table = evaluation.score_outputs(right, samples, brief, training_config.preprocessing)
    scores = evaluation.average_scores(table{% if output == "text" %}, right, samples{% endif %})
{% if output == "text" %}
    best = {"chrf": 100.0, {% if pair == "A2T" %}"wer": 0.0, "cer": 0.0, {% endif %}"exact_match": 1.0, "concept_accuracy": 1.0}
{% elif pair == "I2I" %}
    best = {"mae": 0.0, "psnr": 100.0, "ssim": 1.0, "pixel_distance": 0.0, "concept_accuracy": 1.0}
{% elif pair == "A2A" %}
    best = {"logmel_distance": 0.0, "concept_accuracy": 1.0}
    assert scores["si_sdr"] > 60
{% else %}
    best = {"{{ "pixel" if output == "image" else "logmel" }}_distance": 0.0, "concept_accuracy": 1.0}
{% endif %}
    for name, value in best.items():
        if name in scores:
            assert scores[name] == pytest.approx(value, abs=1e-3), name
{% if output != "text" %}
    assert scores["match_rate"] > 0.95
{% endif %}
    assert set(scores) <= set(evaluation.METRICS)
{% if output == "text" %}


def test_empty_outputs_and_several_right_answers(
    samples: evaluation.Samples, brief: Brief, training_config: TrainingConfig
) -> None:
    limits = training_config.preprocessing
    empty: list[Any] = [""] * len(samples.ids)
    table = evaluation.score_outputs(empty, samples, brief, limits)
    assert evaluation.average_scores(table, empty, samples)["chrf"] == 0
    # The closest right answer counts.
    several = evaluation.Samples(
        samples.ids,
        samples.inputs,
        [["nothing", *r] for r in samples.references],
        None,
        samples.rows,
    )
    right = [rights[0] for rights in samples.references]
    table = evaluation.score_outputs(right, several, brief, limits)
    assert evaluation.average_scores(table, right, several)["chrf"] == pytest.approx(100)
{% endif %}
{% if aligned %}


def test_metrics_match_known_values(training_config: TrainingConfig) -> None:
    limits = training_config.preprocessing
{% if output == "image" %}
    dark, light = (np.full((3, 16, 16), value, dtype=np.uint8) for value in (0, 51))
    assert evaluation.ALIGNED["mae"](light, dark, limits) == pytest.approx(0.2)
    # 20 * log10(255 / 51)
    assert evaluation.ALIGNED["psnr"](light, dark, limits) == pytest.approx(13.979, abs=1e-3)
    # Without structure, only (2ab + c) / (a² + b² + c) is left, with c = (0.01 * 255)².
    assert evaluation.ALIGNED["ssim"](light, dark, limits) == pytest.approx(0.002494, abs=1e-5)
{% else %}
    time = np.arange(limits.output.samples) / limits.output.sample_rate
    tone, other = (np.sin(2 * np.pi * frequency * time) for frequency in (400, 700))
    # The other tone has a tenth of the amplitude, so a hundredth of the power. Volume is ignored.
    assert evaluation.ALIGNED["si_sdr"](0.5 * (tone + 0.1 * other), tone, limits) == pytest.approx(
        20, abs=0.1
    )
    assert evaluation.ALIGNED["logmel_distance"](tone, tone, limits) == 0
{% endif %}
{% endif %}


def test_baseline_returns_the_output_of_the_most_similar_input(
    frame: pd.DataFrame, training_config: TrainingConfig
) -> None:
    limits, train = training_config.preprocessing, frame.head(30)
    known = evaluation.choose_samples(train, limits, number=5, seed=0)
    found = evaluation.NearestInput(train, limits)(known.inputs)
    for output, rights in zip(found, known.references, strict=True):
        np.testing.assert_array_equal(output, rights[0])


@pytest.mark.parametrize(("score", "expected"), [(None, None), (0.5, True), (0.4, False)])
def test_minimum_score(score: float | None, expected: bool | None, brief: Brief) -> None:
    changed = brief.model_copy(update={"primary_metric": "concept_accuracy", "minimum_score": 0.5})
    assert evaluation.meets_minimum(changed, score) is expected


def test_figures_and_analysis_are_written(finished_run: Paths) -> None:
    assert list(finished_run.figures.glob("*.png"))
    assert read_json(finished_run.error_analysis)
