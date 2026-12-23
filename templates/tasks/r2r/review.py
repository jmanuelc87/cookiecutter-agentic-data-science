"""The human review: a local page on which a person scores outputs without knowing who made them.

Everything stays in `reports/review` and `data/processed/evaluation` on this computer. Git ignores
both folders, and nothing sends them to the tracking tool or publishes them.
"""

import csv
import html
import json
import random
import secrets
import shutil
import sys
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .brief import load_brief
from .config import Paths, PreprocessingConfig, read_json, write_json
from .dataset import INPUT_ID, KINDS
from .files import Content
from .resources import PAIR

# Who made an output, by the name of the method in the evaluation.
SOURCES = {"model": "model", "baseline_nearest_input": "baseline", "real": "real"}
SCORES = {1: "unusable", 2: "poor", 3: "acceptable", 4: "good", 5: "very good"}


class ReviewError(RuntimeError):
    """The review is missing or not possible; the message explains why."""


def save_items(
    folder: Path,
    samples: Any,
    outputs: dict[str, list[Content]],
    limits: PreprocessingConfig,
    *,
    number: int,
    run_id: str,
) -> None:
    """Keep some outputs of the evaluation, so that a person can review them later.

    Args:
        folder: Destination; earlier content is deleted.
        samples: The evaluated inputs with their right outputs.
        outputs: Generated outputs by method.
        limits: Limits of both sides.
        number: Number of inputs to keep.
        run_id: Training run of the evaluated model.
    """
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    made = {**outputs, "real": [rights[0] for rights in samples.references]}

    def keep(content: Content, side: str, name: str) -> str:
        """Return a text itself, and the file name of anything else."""
        if isinstance(content, str):
            return content
        generated = name.endswith("_model")
        file = KINDS[side].write(content, folder / name, getattr(limits, side), generated=generated)
        return str(file.name)

    items = [
        {
            INPUT_ID: samples.ids[row],
            "input": keep(samples.inputs[row], "input", f"{row:03d}_input"),
            "outputs": {
                source: keep(made[method][row], "output", f"{row:03d}_{source}")
                for method, source in SOURCES.items()
            },
        }
        for row in range(min(number, len(samples.ids)))
    ]
    content = {"run_id": run_id, "limits": limits.model_dump(), "items": items}
    write_json(folder / "items.json", content)


def prepare(paths: Paths) -> dict[str, Any]:
    """Create the page, or keep it if a review of the same model was already started.

    The page has the outputs in random order. Only `key.json` says who made them.

    Args:
        paths: Project paths.

    Returns:
        Content of `key.json`.
    """
    source = paths.evaluated / "items.json"
    if not source.exists():
        raise ReviewError("there is nothing to review yet; run `make evaluate` first")
    saved, folder = read_json(source), paths.review
    key_file = folder / "key.json"
    if key_file.exists():
        key: dict[str, Any] = read_json(key_file)
        if key["run_id"] == saved["run_id"]:
            return key
        shutil.rmtree(folder)
    limits = PreprocessingConfig.model_validate(saved["limits"])

    def show(value: str, side: str) -> str:
        kind, side_limits = KINDS[side], getattr(limits, side)
        content = value if kind.NAME == "text" else kind.load(paths.evaluated / value, side_limits)
        return str(kind.to_html(content, side_limits))

    entries = [(item, source) for item in saved["items"] for source in SOURCES.values()]
    random.SystemRandom().shuffle(entries)
    key = {"run_id": saved["run_id"], "items": {}}
    sections = []
    for number, (item, source_name) in enumerate(entries, start=1):
        key["items"][str(number)] = {INPUT_ID: item[INPUT_ID], "source": source_name}
        choices = " ".join(
            f'<label><input type="radio" name="{number}" value="{score}"> {score} {name}</label>'
            for score, name in SCORES.items()
        )
        sections.append(
            f"<section><h2>{number} of {len(entries)}</h2>"
            f"<div><h3>Input</h3>{show(item['input'], 'input')}</div>"
            f"<div><h3>Output</h3>{show(item['outputs'][source_name], 'output')}</div>"
            f"<p>{choices}</p></section>"
        )
    good = html.escape(load_brief(paths).good_output)
    folder.mkdir(parents=True)
    page = (
        PAGE.replace("{pair}", PAIR).replace("{good}", good).replace("{items}", "".join(sections))
    )
    (folder / "index.html").write_text(page, encoding="utf-8")
    write_json(key_file, key)
    return key


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Review</title>
<style>
body { font: 16px/1.5 system-ui, sans-serif; max-width: 46rem; margin: 2rem auto; padding: 0 1rem }
section { border-top: 1px solid #ccc; padding: 1rem 0 } section div { display: inline-block; margin-right: 2rem; vertical-align: top }
{% if "image" in [cookiecutter.input_resource, cookiecutter.output_resource] %}img { width: 12rem; image-rendering: pixelated } {% endif %}h2, h3 { font-size: 1rem } label { margin-right: 1rem }
#state { position: sticky; top: 0; background: #fff; padding: .5rem 0; font-weight: bold }
</style>
<h1>{pair} review</h1>
<p>Score how well each output fits its input. Some outputs come from a model, some from a simple method
and some are real. The page does not say which is which. A good output, according to the project brief:
{good}</p>
<p><label>Your name: <input id="reviewer"></label></p>
<p id="state">Write your name first.</p>
{items}
<script>
const state = document.getElementById("state"), reviewer = document.getElementById("reviewer");
document.addEventListener("change", async event => {
  if (event.target.type !== "radio") return;
  if (!reviewer.value.trim()) { event.target.checked = false; reviewer.focus(); return; }
  const body = JSON.stringify({item: event.target.name, score: Number(event.target.value), reviewer: reviewer.value.trim()});
  try {
    const answer = await fetch(location.pathname, {method: "POST", body});
    state.textContent = answer.ok ? await answer.text() : "Not saved: " + await answer.text();
  } catch { state.textContent = "Not saved. Is make review still running?"; }
});
</script></html>
"""


def save_score(paths: Paths, item: str, score: int, reviewer: str) -> int:
    """Save one score, and the summary after the last one.

    Args:
        paths: Project paths.
        item: Number of the output on the page.
        score: Score from 1 to 5.
        reviewer: Name of the person.

    Returns:
        Number of outputs that have no score yet.
    """
    items = read_json(paths.review / "key.json")["items"]
    if item not in items or type(score) is not int or score not in SCORES or not reviewer.strip():
        raise ReviewError("the item, the score or the name of the reviewer is not valid")
    scores = {row["item"]: row for row in read_scores(paths)}
    now = datetime.now(UTC).isoformat(timespec="seconds")
    scores[item] = {"item": item, "score": str(score), "reviewer": reviewer, "saved_at": now}
    with (paths.review / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["item", "score", "reviewer", "saved_at"])
        writer.writeheader()
        writer.writerows(scores[number] for number in sorted(scores, key=int))
    return len(items) - len(scores)


def read_scores(paths: Paths) -> list[dict[str, str]]:
    """Read the scores that were saved so far.

    Args:
        paths: Project paths.

    Returns:
        One entry for each scored output.
    """
    file = paths.review / "scores.csv"
    if not file.exists():
        return []
    with file.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize_review(paths: Paths, run_id: str) -> dict[str, Any]:
    """Average the scores of a complete review.

    Args:
        paths: Project paths.
        run_id: Training run of the model that must have been reviewed.

    Returns:
        Average score by who made the outputs, number of outputs and reviewers.
    """
    if not (paths.review / "key.json").exists():
        raise ReviewError("this model has no human review yet; a person must run `make review`")
    key, scores = read_json(paths.review / "key.json"), read_scores(paths)
    if key["run_id"] != run_id:
        raise ReviewError("the human review belongs to another model; run `make review` again")
    if missing := len(key["items"]) - len(scores):
        raise ReviewError(f"the human review is not complete: {missing} outputs have no score")
    by_source: dict[str, list[int]] = {source: [] for source in SOURCES.values()}
    for row in scores:
        by_source[key["items"][row["item"]]["source"]].append(int(row["score"]))
    averages = {source: round(sum(found) / len(found), 2) for source, found in by_source.items()}
    reviewers = sorted({row["reviewer"] for row in scores})
    return {"average_scores": averages, "outputs": len(scores), "reviewers": reviewers}


def make_server(paths: Paths) -> tuple[ThreadingHTTPServer, str]:
    """Create a server for the page that only this computer can reach.

    Args:
        paths: Project paths.

    Returns:
        The server and the secret address of the page.
    """
    address = f"/{secrets.token_urlsafe(16)}/"
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, status: int, text: str, kind: str = "text/plain") -> None:
            content = text.encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:
            if self.path != address:
                self._answer(404, "not found")
                return
            self._answer(200, (paths.review / "index.html").read_text("utf-8"), "text/html")

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length") or 0)
            if self.path != address or size > 10_000:
                self._answer(404, "not found")
                return
            try:
                content = json.loads(self.rfile.read(size))
                with lock:
                    left = save_score(
                        paths, str(content["item"]), content["score"], str(content["reviewer"])
                    )
            except (KeyError, TypeError, ValueError, ReviewError) as error:
                self._answer(400, str(error))
                return
            done = "All outputs have a score. You can close this page."
            self._answer(200, f"Saved. {left} outputs are left." if left else done)

        def log_message(self, format: str, *args: Any) -> None:
            """Keep the terminal quiet."""

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler), address


def main() -> int:
    """Create the page and save the scores of a person.

    Returns:
        Process exit code.
    """
    paths = Paths()
    try:
        prepare(paths)
    except ReviewError as error:
        print(f"Cannot review: {error}", file=sys.stderr)
        return 1
    if not sys.stdin.isatty():
        print("The page is ready. A person must run `make review` in a terminal to score outputs.")
        return 0
    server, address = make_server(paths)
    print(f"Open http://127.0.0.1:{server.server_port}{address}\nPress Ctrl+C when you are done.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    server.server_close()
    try:
        summary = summarize_review(paths, read_json(paths.review / "key.json")["run_id"])
    except ReviewError as error:
        print(f"{str(error).capitalize()}. Run `make review` again to continue.")
        return 0
    print(f"The review is complete. Average scores: {summary['average_scores']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
