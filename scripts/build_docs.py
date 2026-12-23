"""Create the parts of the site that come from the code: options, trees and command output."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

TEMPLATE = Path(__file__).resolve().parents[1]
FRAGMENTS = TEMPLATE / "docs" / "generated"
EXAMPLES = [
    "customer-churn",
    "store-sales",
    "customer-segments",
    "support-messages",
    "part-defects",
]

# Defaults that Cookiecutter computes.
COMPUTED_DEFAULTS = {
    "copyright_holder": "the value of `author_name`",
    "copyright_year": "the current year",
}

# Notes in the directory trees. `<package>` is the package of the project.
NOTES = {
    ".dvc": "DVC settings (only with DVC)",
    ".env.example": "names of optional settings; copy it to .env",
    ".github/workflows/ci.yml": "runs the checks on GitHub",
    ".template-answers.json": "the options this project was made with",
    "AGENTS.md": "workflow and rules for the agent",
    "CUSTOMIZE.md": "the tasks for the agent",
    "LICENSE": "the license you chose (not with none)",
    "Makefile": "all commands",
    "configs/evaluation.yaml": "protected: split and evaluation settings",
    "configs/training.yaml": "data paths, candidate models, seed",
    "data/external": "data from third parties",
    "data/interim": "validated data",
    "data/processed": "training data, test data and predictions",
    "data/raw": "original data, never changed",
    "docs": "documentation site (only with MkDocs)",
    "dvc.yaml": "the pipeline (only with DVC)",
    "mkdocs.yml": "settings of the site (only with MkDocs)",
    "models": "the trained model",
    "notebooks": "exploration only",
    "project_brief.yaml": "facts that a person must give",
    "references/data-dictionary.md": "what every column means",
    "reports": "results, figures and model card",
    "tests": "tests, all with synthetic data",
    "tests/test_guardrails.py": "protected: leakage and baseline tests",
    "tests/test_network.py": "tests of the network (only with PyTorch)",
    "<package>": "source code",
    "<package>/dataset.py": "loads and checks the data",
    "<package>/evaluation.py": "protected: splits, metrics, baselines",
    "<package>/features.py": "features and preprocessing",
    "<package>/modeling": "model, training and prediction",
    "<package>/modeling/network.py": "the neural network (only with PyTorch)",
    "<package>/modeling/encoder.py": "layers for images, text or audio (only with PyTorch)",
    "<package>/modeling/pretrained.py": "loads pretrained models (only with PyTorch)",
    "<package>/samples.py": "reads and checks samples (not with tabular data)",
    "<package>/tracking.py": "the only module that uses the tracking tool",
}


def table(header: list[str], rows: list[list[str]]) -> str:
    """Format a Markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines) + "\n"


def option_fragments(context: dict[str, Any], schema: dict[str, Any]) -> dict[str, str]:
    """Describe every option, from `cookiecutter.json` and `answers.schema.json`."""
    fragments, overview = {}, []
    for name, field in schema["properties"].items():
        prompt = context["__prompts__"][name]
        if "enum" in field:
            values = ", ".join(f"`{value}`" for value in field["enum"])
            default = f"`{field['default']}`"
            limits = "Exactly one of the values"
            meanings = prompt if isinstance(prompt, dict) else {}
            detail = table(
                ["Value", "Meaning"],
                [
                    [
                        f"`{value}`" + (" (default)" if value == field["default"] else ""),
                        meanings.get(value, f"{prompt} {value}").removeprefix(f"{value}: "),
                    ]
                    for value in field["enum"]
                ],
            )
        else:
            values = "text"
            default = COMPUTED_DEFAULTS.get(name) or f"`{field['default'] or 'empty'}`"
            if field["default"] == "":
                default = "empty"
            limits = field["description"]
            if "maxLength" in field:
                limits += f" At most {field['maxLength']} characters."
            required = "yes" if name in schema["required"] else "no"
            detail = table(["Required", "Default", "Rules"], [[required, default, limits]])
        overview.append([f"[`{name}`](#{name})", values, default, limits])
        fragments[f"options/{name}.md"] = detail
    fragments["options/overview.md"] = table(["Option", "Values", "Default", "Rules"], overview)
    return fragments


def tree(project: Path) -> str:
    """Draw the directory tree of a project, with notes."""
    [module] = [path.parent.name for path in project.glob("*/__init__.py")]
    lines = [(f"{project.name}/", "")]

    def visit(folder: Path, indent: str) -> None:
        entries = [path for path in folder.iterdir() if path.name != ".gitkeep"]
        entries.sort(key=lambda path: (path.is_file(), path.name))
        for entry in entries:
            is_last = entry == entries[-1]
            name = entry.relative_to(project).as_posix()
            if name.split("/")[0] == module:
                name = name.replace(module, "<package>", 1)
            label = entry.name + ("/" if entry.is_dir() else "")
            lines.append((f"{indent}{'└── ' if is_last else '├── '}{label}", NOTES.get(name, "")))
            if entry.is_dir():
                visit(entry, indent + ("    " if is_last else "│   "))

    visit(project, "")
    width = max(len(label) for label, note in lines if note) + 2
    return "".join((f"{label:<{width}}# {note}" if note else label) + "\n" for label, note in lines)


def copy_template(folder: Path) -> Path:
    """Copy the files of the template, so that commands run as in a new clone."""
    copy = folder / "cookiecutter-agentic-data-science"
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=TEMPLATE,
        capture_output=True,
        text=True,
        check=True,
    )
    for name in filter(None, listed.stdout.split("\0")):
        if (TEMPLATE / name).is_file():
            (copy / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(TEMPLATE / name, copy / name)
    return copy


def run(command: str, folder: Path, root: Path, *, fails: bool = False) -> str:
    """Run a command and return it with its output, without local paths."""
    arguments = command.split()
    if arguments[:2] == ["uv", "run"]:
        arguments = [sys.executable, *arguments[2:]]
    # `make site` runs this script; without its variables, Make prints the same as in a terminal.
    environment = {name: value for name, value in os.environ.items() if not name.startswith("MAKE")}
    result = subprocess.run(
        arguments,
        cwd=folder,
        env=environment | {"PYTHONIOENCODING": "utf-8"},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if (result.returncode != 0) != fails:
        raise RuntimeError(f"{command} returned {result.returncode}:\n{result.stdout}")
    return f"$ {command}\n{result.stdout}".replace(str(root), "/path/to")


def project_fragments() -> dict[str, str]:
    """Generate the examples and record the commands, their output and the files."""
    fragments = {}
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        template = copy_template(root)
        for name in EXAMPLES:
            command = f"uv run scripts/generate.py --answers examples/{name}/answers.json"
            check = run(f"{command} --dry-run --output-dir ..", template, root)
            generate = run(f"{command} --output-dir ..", template, root)
            fragments[f"output/{name}.txt"] = f"{check}\n{generate}"
            fragments[f"trees/{name}.txt"] = tree(root / name)
            fragments[f"output/{name}-make.txt"] = run("make", root / name, root)
        wrong = {"project_name": "Customer Churn", "framwork": "pytorch", "task": "ranking"}
        (root / "answers.json").write_text(json.dumps(wrong), encoding="utf-8")
        fragments["output/wrong-answers.txt"] = run(
            "uv run scripts/generate.py --answers ../answers.json --dry-run",
            template,
            root,
            fails=True,
        )
    trees = "".join(text for name, text in fragments.items() if name.startswith("trees/"))
    if unused := [note for note in NOTES.values() if note not in trees]:
        raise RuntimeError(f"NOTES describes files that no longer exist: {unused}")
    return fragments


def build(folder: Path = FRAGMENTS) -> None:
    """Write all fragments to a folder and delete old ones."""
    context = json.loads((TEMPLATE / "cookiecutter.json").read_text(encoding="utf-8"))
    schema = json.loads((TEMPLATE / "answers.schema.json").read_text(encoding="utf-8"))
    fragments = option_fragments(context, schema) | project_fragments()
    shutil.rmtree(folder, ignore_errors=True)
    for name, text in fragments.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    build()
