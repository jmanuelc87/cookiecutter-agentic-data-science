{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from {{ cookiecutter.__module_name }} import dataset, synthetic
from {{ cookiecutter.__module_name }}.brief import Brief
from {{ cookiecutter.__module_name }}.config import Paths, TrainingConfig, read_json
from {{ cookiecutter.__module_name }}.resources import input_kind, output_kind


def test_synthetic_data_matches_schema_and_brief(brief: Brief) -> None:
    raw = dataset.make_synthetic_data(30)
    assert list(raw.columns) == list(dataset.SCHEMA)
    dataset.validate_schema(raw, brief)
    pd.testing.assert_frame_equal(raw, dataset.make_synthetic_data(30))


def test_data_dictionary_describes_every_column() -> None:
    text = (Paths().root / "references" / "data-dictionary.md").read_text(encoding="utf-8")
    assert not [name for name in dataset.SCHEMA if f"`{name}`" not in text]


def test_the_reader_recognizes_real_outputs(
    frame: pd.DataFrame, training_config: TrainingConfig
) -> None:
    limits = training_config.preprocessing
    outputs = dataset.load_contents(frame, "output", limits)
    found = [synthetic.read_concept(output, limits) for output in outputs]
    right = [tuple(str(concept).split()) for concept in frame[dataset.CONCEPT]]
    assert np.mean([a == b for a, b in zip(found, right, strict=True)]) >= 0.98
    assert len(set(right)) == len(synthetic.CONCEPTS) == 12


def test_schema_errors_name_the_column_but_not_the_values(brief: Brief) -> None:
    raw = dataset.make_synthetic_data(5)
    with pytest.raises(dataset.SchemaError, match="duplicate values in pair_id") as caught:
        dataset.validate_schema(pd.concat([raw, raw.head(1)]), brief)
    assert str(raw[dataset.PAIR_ID].iloc[0]) not in str(caught.value)
    with pytest.raises(dataset.SchemaError, match="missing columns"):
        dataset.validate_schema(raw.drop(columns=dataset.INPUT_ID), brief)
    with pytest.raises(dataset.SchemaError, match="unexpected columns"):
        dataset.validate_schema(raw.assign(surprise=1), brief)


def test_report_names_every_problem_and_changes_nothing(
    frame: pd.DataFrame, training_config: TrainingConfig
) -> None:
    given, wanted = (dataset.content_column(frame, side) for side in dataset.SIDES)
    pairs = frame[[dataset.PAIR_ID, dataset.INPUT_ID, given, wanted]].head(4).copy()
    pairs[dataset.PAIR_ID] = ["good", "no input", "no output", "second output"]
    pairs.iloc[1, 2], pairs.iloc[2, 3] = "", ""
    pairs.iloc[3, [1, 2]] = pairs.iloc[0, [1, 2]]
    before = pairs.copy()
    _, report = dataset.inspect_pairs(pairs, training_config.preprocessing)
    problems = {kind: entry["ids"] for kind, entry in report["problems"].items()}
    assert problems == {"input_missing_side": ["no input"], "output_missing_side": ["no output"]}
    assert report["inputs_with_several_outputs"] == {
        "count": 1,
        "ids": [pairs[dataset.INPUT_ID].iloc[0]],
    }
    assert report["warnings"]["input"]["duplicate"]["ids"] == ["good", "second output"]
    pd.testing.assert_frame_equal(pairs, before)
    with pytest.raises(dataset.SchemaError, match="Nothing was deleted"):
        dataset.fail_on_problems(report, "")
{% if pair != "T2T" %}
{% set side = "input" if input != "text" else "output" %}


def test_broken_and_unlisted_files_are_reported(
    tmp_path: Path, frame: pd.DataFrame, training_config: TrainingConfig
) -> None:
    folder = tmp_path / "{{ side }}s"
    folder.mkdir()
    contents = {"empty": b"", "broken": b"nothing", "other": b"unlisted"}
    for name, content in contents.items():
        (folder / name).write_bytes(content)
    names = ["empty", "broken", "missing"]
    pairs = frame.head(3).assign(
        **{dataset.PAIR_ID: names, "{{ side }}_path": [str(folder / name) for name in names]}
    )
    pairs = pairs[list(dataset.SCHEMA)]
    _, report = dataset.inspect_pairs(pairs, training_config.preprocessing, tmp_path)
    assert {kind: entry["ids"] for kind, entry in report["problems"].items()} == {
        "{{ side }}_empty": ["empty"],
        "{{ side }}_missing": ["missing"],
        "{{ side }}_unreadable": ["broken"],
    }
    assert dataset.find_unlisted(pairs, tmp_path) == ["{{ side }}s/other"]
    assert {file.name: file.read_bytes() for file in folder.iterdir()} == contents


@pytest.mark.parametrize(
    "path", ["/etc/hosts", "../secret", "a/../../secret", "C:\\secret", "link/secret"]
)
def test_paths_that_lead_outside_the_folder_are_rejected(path: str, tmp_path: Path) -> None:
    folder = tmp_path / "{{ side }}s"
    folder.mkdir()
    (folder / "link").symlink_to(tmp_path)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"pair_id,input_id,{{ side }}_path\n1,1,sub/fine\n2,2,{path}\n", "utf-8")
    with pytest.raises(dataset.SchemaError, match="lead outside"):
        dataset.read_raw(manifest)
{% endif %}
{% if "text" in [input, output] %}
{% set side = "input" if input == "text" else "output" %}


def test_long_texts_are_cut_and_reported(
    frame: pd.DataFrame, training_config: TrainingConfig
) -> None:
    limits = training_config.preprocessing
    text = "ñ" * (limits.{{ side }}.maximum_characters + 5)
    pairs = frame[list(dataset.SCHEMA)].head(1).assign({{ side }}_text=text)
    _, report = dataset.inspect_pairs(pairs, limits)
    assert report["warnings"]["{{ side }}"]["cut_off"]["count"] == 1
    kept = dataset.load_contents(pairs, "{{ side }}", limits)[0]
    assert len(kept) == limits.{{ side }}.maximum_characters
    array = {{ side }}_kind.to_array(kept, limits.{{ side }})
    assert {{ side }}_kind.from_array(array, limits.{{ side }}) == kept
{% endif %}
{% if "audio" in [input, output] %}
{% set side = "input" if input == "audio" else "output" %}


def test_long_sounds_are_cut_and_reported(tmp_path: Path, training_config: TrainingConfig) -> None:
    limits = training_config.preprocessing.{{ side }}
    longer = np.sin(np.arange(2 * limits.samples) / 5) * 0.3
    file = {{ side }}_kind.write(longer, tmp_path / "long", limits, generated=False)
    assert "cut_off" in {{ side }}_kind.check(file, limits).warnings
    assert len({{ side }}_kind.load(file, limits)) == limits.samples
    assert {{ side }}_kind.load_array(file, limits).shape == {{ side }}_kind.array_shape(limits)
{% endif %}
{% if "image" in [input, output] %}
{% set side = "input" if input == "image" else "output" %}


def test_other_image_sizes_are_resized_and_reported(
    tmp_path: Path, training_config: TrainingConfig
) -> None:
    limits = training_config.preprocessing.{{ side }}
    larger = np.full((3, 2 * limits.height, 3 * limits.width), 90, dtype=np.uint8)
    file = {{ side }}_kind.write(larger, tmp_path / "large", limits, generated=False)
    assert "resized" in {{ side }}_kind.check(file, limits).warnings
    assert {{ side }}_kind.load_array(file, limits).shape == {{ side }}_kind.array_shape(limits)
{% endif %}


def test_generated_pairs_need_permission(finished_run: Paths, brief: Brief) -> None:
    """A manifest that says so is enough; {{ "texts are also compared with data/generated" if output == "text" else "files are also recognized by their mark" }}."""
    raw = dataset.make_synthetic_data(4).assign(**{dataset.GENERATED: "true"})
    with pytest.raises(dataset.SchemaError, match="generated_training_data_allowed"):
        dataset.validate_schema(raw, brief)
    allowed = brief.model_copy(update={"generated_training_data_allowed": True})
    assert len(dataset.validate_schema(raw, allowed)) == 4
    assert finished_run.root


def test_demo_data_never_replaces_other_data(tmp_path: Path) -> None:
    paths = Paths(tmp_path)
    shutil.copytree(Paths().root / "configs", tmp_path / "configs")
    file = tmp_path / "data" / "raw" / "outputs" / "holiday"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"real")
    with pytest.raises(dataset.SchemaError, match="nothing was written"):
        dataset.write_demo_data(paths)
    assert file.read_bytes() == b"real"


def test_report_has_ids_and_numbers_only(finished_run: Paths) -> None:
    report = read_json(finished_run.data_report)
    assert report["problems"] == {} and report["unlisted_files"] == 0
    assert report["generated_pairs"]["count"] == 0
    assert str(finished_run.root) not in json.dumps(report)


def test_hash_covers_the_manifest_and_both_sides(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("a", encoding="utf-8")
    hashes = [dataset.hash_data(manifest)]
    for folder in ("inputs", "outputs"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "one").write_bytes(b"1")
        hashes.append(dataset.hash_data(manifest))
    manifest.write_text("b", encoding="utf-8")
    hashes.append(dataset.hash_data(manifest))
    assert len(set(hashes)) == len(hashes)


def test_both_kinds_offer_the_same_functions() -> None:
    shared = ("check", "load", "to_array", "load_array", "from_array", "to_html", "find_similar")
    assert all(hasattr(kind, name) for kind in (input_kind, output_kind) for name in shared)
