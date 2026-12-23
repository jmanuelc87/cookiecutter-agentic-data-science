{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
from typing import Any

import pytest
from pydantic import ValidationError

from {{ cookiecutter.__module_name }}.brief import Brief, load_brief
from {{ cookiecutter.__module_name }}.config import Paths


def ready_content() -> dict[str, Any]:
    side = {"source": "Own archive", "license": "Owned", "permission": "Head of the archive"}
    return {
        "status": "ready",
        "purpose": "Save time in the archive.",
        "good_output": "It says the same as the input.",
        "pairs_aligned": False,
        "several_good_outputs": True,
        "inputs": side,
        "outputs": side,
        "people": {"appear": False, "consent_confirmed": False, "consent_document": None},
        "output_use": "Inside the archive.",
        "disclosure": "A note says that it is generated.",
        "generated_training_data_allowed": False,
        "primary_metric": "{{ "chrf" if output == "text" else "human_review" }}",
        "minimum_score": 3,
        "reviewer": "Head of the archive",
        "acceptance_rule": "At least 3 on average.",
        "group_column": None,
        "independence_confirmed_by": "Head of the archive",
        "split": {"strategy": "random", "column": None},
        "data_sensitivity": "internal",
        "external_services": {
            "data_allowed": False,
            "run_data_allowed": False,
            "cloud_gpu_allowed": False,
        },
        "other_constraints": [],
    }


def test_project_brief_is_valid() -> None:
    load_brief(Paths())


def test_complete_ready_brief_is_accepted() -> None:
    assert Brief.model_validate(ready_content()).status == "ready"


@pytest.mark.parametrize("field", sorted(ready_content()))
def test_ready_brief_needs_every_field(field: str) -> None:
    content = ready_content()
    del content[field]
    with pytest.raises(ValidationError, match=field):
        Brief.model_validate(content)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("purpose", "DEMO: something"),
        ("inputs", {"source": "DEMO: x", "license": "x", "permission": "x"}),
        ("outputs", {"source": "x", "license": "x", "permission": "DEMO: x"}),
        ("primary_metric", "concept_accuracy"),
        ("data_sensitivity", "synthetic"),
    ],
)
def test_ready_brief_rejects_demo_values(field: str, value: Any) -> None:
    with pytest.raises(ValidationError, match=field):
        Brief.model_validate(ready_content() | {field: value})


@pytest.mark.parametrize(
    ("confirmed", "document", "is_valid"),
    [
        (False, None, False),
        (True, None, False),
        (False, "Folder 7", False),
        (True, "Folder 7", True),
    ],
)
def test_real_people_need_documented_consent(
    confirmed: bool, document: str | None, is_valid: bool
) -> None:
    people = {"appear": True, "consent_confirmed": confirmed, "consent_document": document}
    content = ready_content() | {"people": people}
    if is_valid:
        assert Brief.model_validate(content).people.appear
    else:
        with pytest.raises(ValidationError, match="consent"):
            Brief.model_validate(content)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"independence_confirmed_by": None}, "name a group_column"),
        ({"group_column": "speaker"}, "must be group or time"),
        ({"split": {"strategy": "group", "column": "speaker"}}, "needs a group_column"),
{% if aligned %}
        ({"primary_metric": "{{ "ssim" if output == "image" else "si_sdr" }}"}, "needs pairs_aligned"),
{% else %}
        ({"pairs_aligned": True}, "only possible for image to image"),
{% endif %}
{% if output == "text" %}
        ({"primary_metric": "exact_match"}, "needs several_good_outputs"),
{% endif %}
    ],
)
def test_contradictions_are_rejected(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Brief.model_validate(ready_content() | changes)
