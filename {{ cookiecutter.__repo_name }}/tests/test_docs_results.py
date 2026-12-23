import shutil
from pathlib import Path

from {{ cookiecutter.__module_name }} import docs_results
from {{ cookiecutter.__module_name }}.config import Paths, read_json


def test_page_without_results(tmp_path: Path) -> None:
    assert "no results yet" in docs_results.build(tmp_path).read_text(encoding="utf-8")


def test_page_shows_the_last_run(finished_run: Paths, tmp_path: Path) -> None:
    shutil.copytree(finished_run.reports, tmp_path / "reports")
    page = docs_results.build(tmp_path).read_text(encoding="utf-8")
    record = read_json(finished_run.run_record)
    assert f"{record['result']['score']:.4f}" in page
    for name in record["metrics"]["test"]:
        assert name.replace("_", " ").capitalize() in page
    for explanation in record["metric_explanations"].values():
        assert explanation in page
    for figure in finished_run.figures.glob("*.png"):
        assert f"figures/{figure.name}" in page
        assert (tmp_path / "docs" / "generated" / "figures" / figure.name).exists()
