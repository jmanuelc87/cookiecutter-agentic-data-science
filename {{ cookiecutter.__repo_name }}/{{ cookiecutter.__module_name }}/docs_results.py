"""Build the results page of the documentation from `reports/run.json`.

Uses only the standard library, so the site builds without the project's dependencies.
"""

import json
import shutil
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def _number(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.4f}"


{% if cookiecutter.task in ["anomaly_detection", "clustering"] %}
def _acceptance(result: dict[str, Any]) -> list[str]:
    lines = ["- **These are findings to review, not proven facts.**"]
    if result["minimum_score"] is not None:
        met = "met" if result["meets_minimum"] else "not met"
        lines.append(f"- **Required:** {result['minimum_score']} ({met})")
    if result["reviewer"]:
        lines.append(f"- **Must be reviewed by:** {result['reviewer']}")
{% if cookiecutter.task == "anomaly_detection" %}
    if result["beats_baselines"] is not None:
        better = "yes" if result["beats_baselines"] else "no"
        lines.append(f"- **Better than every baseline:** {better}")
{% else %}
    better = "yes" if result["beats_baselines"] else "no"
    lines.append(f"- **Better than the same model on shuffled data:** {better}")
    lines.append(f"- **Evidence that groups exist:** {result['evidence_of_groups']}")
{% endif %}
    return lines


{% endif %}
{% if cookiecutter.task == "r2r" %}
def _checks(run: dict[str, Any]) -> list[str]:
    """Describe what decides about a generative model besides its score."""
    result, wrong = run["result"], run["checks"]["wrong_input"]
    copies = f"{result['copied_outputs']} of {run['evaluated_inputs']}"
    met = {True: "met", False: "not met", None: "a person must decide"}[result["meets_minimum"]]
    return [
        f"- **Pair:** {run['pair']}",
        f"- **Required:** {result['minimum_score']} ({met})",
        f"- **Better than every baseline:** {'yes' if result['beats_baselines'] else 'no'}",
        f"- **Uses its input:** {'yes' if result['uses_input'] else '**no**'} "
        f"({wrong['metric']} {_number(wrong['score_with_right_inputs'])}, with wrong inputs "
        f"{_number(wrong['score_with_wrong_inputs'])})",
        f"- **Almost identical to training outputs:** {copies}",
{% if cookiecutter.output_resource != "text" %}
        "- **Human review:** see `reports/review` on the computer of the reviewer",
{% endif %}
    ]


{% endif %}
def render_results(run: dict[str, Any], figures: list[str]) -> str:
    """Write the results page as Markdown.

    Args:
        run: Content of `reports/run.json`.
        figures: File names in the generated `figures` folder.

    Returns:
        Markdown text.
    """
    result, scores = run["result"], run["metrics"]["test"]
    metrics = list(scores["model"])
    commit = run["git"]["commit"] or "none"
    lines = [
        "# Results",
        "",
        "This page is generated from `reports/run.json`. Do not edit it.",
        "",
        f"- **{result['primary_metric']} on test data:** {_number(result['score'])} "
        f"({'higher' if run['higher_is_better'] else 'lower'} is better)",
{% if cookiecutter.task in ["anomaly_detection", "clustering"] %}
        *_acceptance(result),
{% elif cookiecutter.task == "r2r" %}
        *_checks(run),
{% else %}
        f"- **Required:** {result['minimum_score']} "
        f"({'met' if result['meets_minimum'] else 'not met'})",
        f"- **Better than every baseline:** {'yes' if result['beats_baselines'] else 'no'}",
{% endif %}
        f"- **Selected model:** {run['selected_model']}",
        f"- **Evaluated:** {run['evaluated_at']}",
        f"- **Git commit:** `{commit}`",
        f"- **Tracking run:** `{run['tracking']['run_id']}`",
        "",
        "## Test metrics",
        "",
        f"| Model | {' | '.join(metrics)} |",
        f"|---|{'---|' * len(metrics)}",
    ]
    for name, values in scores.items():
        lines.append(f"| {_label(name)} | {' | '.join(_number(values[m]) for m in metrics)} |")
    lines += ["", *(f"- **{name}:** {text}" for name, text in run["metric_explanations"].items())]
    if figures:
        lines += ["", "## Figures"]
    for figure in figures:
        title = _label(Path(figure).stem)
        lines += ["", f"### {title}", "", f"![{title}](figures/{figure})"]
    return "\n".join(lines) + "\n"


def build(root: Path) -> Path:
    """Replace `docs/generated` with the results of the last run.

    Args:
        root: Project folder.

    Returns:
        The results page.
    """
    target = root / "docs" / "generated"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    page = target / "results.md"
    run_record = root / "reports" / "run.json"
    if run_record.exists():
        figures = sorted((root / "reports" / "figures").glob("*.png"))
        if figures:
            (target / "figures").mkdir()
        for figure in figures:
            shutil.copy(figure, target / "figures" / figure.name)
        run = json.loads(run_record.read_text(encoding="utf-8"))
        text = render_results(run, [figure.name for figure in figures])
    else:
        text = "# Results\n\nThere are no results yet. Run `make pipeline`, then `make docs`.\n"
    page.write_text(text, encoding="utf-8")
    return page


if __name__ == "__main__":
    build(PROJECT_ROOT)
