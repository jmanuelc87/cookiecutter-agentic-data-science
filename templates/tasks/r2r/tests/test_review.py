{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from {{ cookiecutter.__module_name }} import evaluation, review{% if output != "text" %}, tracking{% endif %}

from {{ cookiecutter.__module_name }}.brief import Brief
from {{ cookiecutter.__module_name }}.config import Paths, TrainingConfig{% if output != "text" %}, write_json{% endif %}



@pytest.fixture
def paths(
    tmp_path: Path, frame: pd.DataFrame, brief: Brief, training_config: TrainingConfig
) -> Iterator[Paths]:
    """A folder with two evaluated inputs. No model is needed."""
    paths, limits = Paths(tmp_path), training_config.preprocessing
    paths.brief.write_bytes(Paths().brief.read_bytes())
    samples = evaluation.choose_samples(frame, limits, number=2, seed=0)
    right = [rights[0] for rights in samples.references]
    outputs = {"model": right, "baseline_nearest_input": right}
    review.save_items(paths.evaluated, samples, outputs, limits, number=9, run_id="this-run")
    yield paths


def test_page_does_not_say_who_made_an_output(paths: Paths) -> None:
    key = review.prepare(paths)["items"]
    assert sorted(item["source"] for item in key.values()) == sorted(
        ["model", "baseline", "real"] * 2
    )
    page = (paths.review / "index.html").read_text(encoding="utf-8")
    assert page.count("<section>") == 6
    items = page[page.index("<section>") : page.index("<script>")]
    assert not [word for word in ("model", "baseline", "real", "_path") if f">{word}" in items]
    assert not [item["input_id"] for item in key.values() if item["input_id"] in page]
    assert "http" not in items
    # Reviewing again continues with the same page.
    assert review.prepare(paths)["items"] == key


def test_scores_are_saved_and_must_be_complete(paths: Paths) -> None:
    with pytest.raises(review.ReviewError, match="no human review"):
        review.summarize_review(paths, "this-run")
    key = review.prepare(paths)["items"]
    points = {"model": 4, "baseline": 2, "real": 5}
    for number, item in list(key.items())[:-1]:
        assert review.save_score(paths, number, points[item["source"]], "Ana") > 0
    with pytest.raises(review.ReviewError, match="1 outputs have no score"):
        review.summarize_review(paths, "this-run")
    last, item = list(key.items())[-1]
    assert review.save_score(paths, last, points[item["source"]], "Ana") == 0
    summary = review.summarize_review(paths, "this-run")
    assert summary == {"average_scores": points, "outputs": 6, "reviewers": ["Ana"]}
    assert len(pd.read_csv(paths.review / "scores.csv")) == 6
    with pytest.raises(review.ReviewError, match="another model"):
        review.summarize_review(paths, "newer-run")


@pytest.mark.parametrize(
    ("item", "score", "reviewer"), [("99", 3, "Ana"), ("1", 6, "Ana"), ("1", 3, " ")]
)
def test_invalid_scores_are_rejected(item: str, score: int, reviewer: str, paths: Paths) -> None:
    review.prepare(paths)
    with pytest.raises(review.ReviewError, match="not valid"):
        review.save_score(paths, item, score, reviewer)


def test_only_the_secret_address_on_this_computer_works(paths: Paths) -> None:
    review.prepare(paths)
    server, address = review.make_server(paths)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    assert host == "127.0.0.1"
    root = f"http://127.0.0.1:{port}"
    content = json.dumps({"item": "1", "score": 3, "reviewer": "Ana"}).encode()
    try:
        with urllib.request.urlopen(root + address, timeout=5) as answer:
            assert b"<section>" in answer.read()
        with urllib.request.urlopen(root + address, content, timeout=5) as answer:
            assert b"5 outputs are left" in answer.read()
        for data in (None, content):
            with pytest.raises(urllib.error.HTTPError, match="404"):
                urllib.request.urlopen(root + "/", data, timeout=5)
    finally:
        server.shutdown()
        server.server_close()


def test_review_files_are_not_in_git() -> None:
    ignored = (Paths().root / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {"/reports/review/", "/data/generated/", "/data/processed/evaluation/"} <= set(ignored)
{% if output != "text" %}


{% if cookiecutter.tracking == "wandb" %}
def test_promotion_needs_a_complete_human_review(
    paths: Paths, brief: Brief, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WANDB_MODE", "online")
    services = brief.external_services.model_copy(update={"run_data_allowed": True})
    brief = brief.model_copy(update={"external_services": services})
{% else %}
def test_promotion_needs_a_complete_human_review(paths: Paths, brief: Brief) -> None:
{% endif %}
    record = {
        "tracking": {"run_id": "this-run", "tool": tracking.TOOL, "model_version": "1"},
        "result": {},
    }
    for file in (paths.run_record, paths.training_record):
        write_json(file, record)
    ready = brief.model_copy(update={"status": "ready"})
    with pytest.raises(tracking.TrackingError, match="make review"):
        tracking.check_promotion(paths, ready)
    for number in review.prepare(paths)["items"]:
        with pytest.raises(tracking.TrackingError, match="review"):
            tracking.check_promotion(paths, ready)
        review.save_score(paths, number, 4, "Ana")
    result = tracking.check_promotion(paths, ready)["result"]
    assert result["human_review"]["average_scores"]["model"] == 4
{% endif %}
