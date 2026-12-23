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
        f"- **{result['primary_metric']} on test data:** {result['score']:.4f}",
        f"- **Required:** {result['minimum_score']} "
        f"({'met' if result['meets_minimum'] else 'not met'})",
        f"- **Better than every baseline:** {'yes' if result['beats_baselines'] else 'no'}",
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
        lines.append(f"| {_label(name)} | {' | '.join(f'{values[m]:.4f}' for m in metrics)} |")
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
