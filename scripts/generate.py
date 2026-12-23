"""Generate a project from an answers file, without prompts."""

import argparse
import difflib
import json
import keyword
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from cookiecutter.exceptions import CookiecutterException
from cookiecutter.generate import generate_context
from cookiecutter.main import cookiecutter
from cookiecutter.prompt import prompt_for_config
from jsonschema import Draft202012Validator

TEMPLATE = Path(__file__).resolve().parents[1]
JINJA_MARKERS = ("{{", "{%", "{#")


class AnswersError(ValueError):
    """The answers cannot be used; the message says which field is wrong."""


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    names = [name for name, _ in pairs]
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        raise AnswersError(f"{', '.join(repeated)}: given more than once")
    return dict(pairs)


def read_answers(path: Path) -> Any:
    """Read the answers file."""
    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(text, object_pairs_hook=_reject_duplicates)
    except (OSError, UnicodeDecodeError) as error:
        raise AnswersError(f"--answers: cannot read {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise AnswersError(f"--answers: {path} is not valid JSON: {error}") from error


def find_problems(answers: Any, schema: dict[str, Any]) -> Iterator[str]:
    """Describe everything that is wrong with the answers."""
    fields = schema["properties"]
    for error in Draft202012Validator(schema).iter_errors(answers):
        if error.validator == "additionalProperties":
            for name in sorted(set(answers) - set(fields)):
                guess = difflib.get_close_matches(name, fields, n=1)
                hint = f" Did you mean {guess[0]}?" if guess else ""
                yield f"{name}: unknown option.{hint} Valid options: {', '.join(fields)}"
        elif error.validator == "required":
            for name in sorted(set(schema["required"]) - set(answers)):
                yield f"{name}: required. {fields[name]['description']}"
        elif error.path:
            name = str(error.path[0])
            valid = fields[name].get("enum")
            expected = f"Valid values: {', '.join(valid)}" if valid else describe(fields[name])
            yield f"{name}: invalid value {error.instance!r}. {expected}"
        else:
            yield f"the answers must be a JSON object with these options: {', '.join(fields)}"
    if isinstance(answers, dict):
        for name, value in answers.items():
            if isinstance(value, str) and any(marker in value for marker in JINJA_MARKERS):
                yield f"{name}: must not contain template syntax ({' '.join(JINJA_MARKERS)})"


def describe(field: dict[str, Any]) -> str:
    """Describe the valid values of a free-text field."""
    limit = f" At most {field['maxLength']} characters." if "maxLength" in field else ""
    return f"Valid values: {field['description']}{limit}"


def set_unused(answers: dict[str, Any]) -> dict[str, Any]:
    """Set the options that do not apply to the chosen task, if they were left out."""
    return {"data_type": "none"} | answers if answers.get("task") == "r2r" else answers


def complete_answers(answers: dict[str, Any]) -> dict[str, Any]:
    """Add defaults and computed names exactly as Cookiecutter does."""
    answers = set_unused(answers)
    context = generate_context(TEMPLATE / "cookiecutter.json", extra_context=answers)
    return dict(prompt_for_config(context, no_input=True))


def check_names(resolved: dict[str, Any]) -> None:
    """Check the computed names; the pre-generation hook applies the same rules."""
    name = resolved["__module_name"]
    if not name.isascii() or not name.isidentifier():
        reason = "is not a valid Python identifier. Start with a letter"
    elif keyword.iskeyword(name) or keyword.issoftkeyword(name):
        reason = "is a Python keyword"
    elif name in resolved["_reserved_module_names"] or name in sys.stdlib_module_names:
        reason = "clashes with a project folder, a dependency or the standard library"
    else:
        return
    raise AnswersError(f"project_name: the derived package name '{name}' {reason}")


def check_combination(resolved: dict[str, Any]) -> None:
    """Check that the options fit together; the pre-generation hook has the same rules."""
    data_type, task = resolved["data_type"], resolved["task"]
    framework = resolved["framework"]
    resources = {name: resolved[name] for name in ("input_resource", "output_resource")}
    if task == "r2r":
        if missing := [name for name, value in resources.items() if value == "none"]:
            raise AnswersError(
                f"{', '.join(missing)}: required for r2r. Valid values: text, image, audio"
            )
        if data_type != "none":
            raise AnswersError(
                f"data_type: {data_type} does not apply to r2r, where input_resource and "
                "output_resource describe the data. Leave data_type out, or use none"
            )
        if framework != "pytorch":
            raise AnswersError(f"framework: {framework} is not available for r2r. Use pytorch")
        return
    if extra := [name for name, value in resources.items() if value != "none"]:
        raise AnswersError(
            f"{', '.join(extra)}: only for the task r2r. Leave it out for {task}, or use none"
        )
    if data_type == "none":
        raise AnswersError(
            f"data_type: none is only for the task r2r. For {task}, use tabular, image, text or "
            "audio"
        )
    if data_type != "tabular" and task == "forecasting":
        raise AnswersError(
            f"task: forecasting is not available for {data_type} data. The closest choices are "
            "regression with a time split, or data_type tabular for numbers measured over time"
        )
    if data_type in ("image", "audio") and framework != "pytorch":
        raise AnswersError(
            f"framework: {framework} is not available for {data_type} data. Use pytorch, or "
            "data_type tabular for features that are already calculated"
        )
    if (data_type, task) == ("tabular", "clustering") and framework != "sklearn":
        raise AnswersError(
            f"framework: {framework} is not available for clustering of tabular data. Use sklearn"
        )


def check_copyright(resolved: dict[str, Any]) -> None:
    """Check the copyright holder; the pre-generation hook applies the same rules."""
    holder = resolved["copyright_holder"].strip()
    if len(holder.splitlines()) > 1:
        raise AnswersError("copyright_holder: must be on one line")
    is_placeholder = holder.strip("<>[]{} ").casefold() in resolved["_placeholder_holders"]
    if resolved["license"] != "none" and is_placeholder:
        raise AnswersError(
            f"copyright_holder: {holder!r} is not a name. The license {resolved['license']} needs "
            "the person or organization that holds the copyright"
        )


def template_commit() -> str | None:
    """Return the template's commit, marked `-dirty` if it has local changes."""

    def git(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments], cwd=TEMPLATE, capture_output=True, text=True, check=False
            )
        except FileNotFoundError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = git("rev-parse", "--verify", "--quiet", "HEAD")
    return f"{commit}-dirty" if commit and git("status", "--porcelain") else commit


def generate(answers: dict[str, Any], resolved: dict[str, Any], output_dir: Path) -> Path:
    """Generate the project and record how it was made."""
    # Cookiecutter always saves a replay file, so send it to a folder that is deleted.
    # A dictionary as `default_config` also makes it ignore the user's own config.
    with tempfile.TemporaryDirectory() as folder:
        project = Path(
            cookiecutter(
                str(TEMPLATE),
                no_input=True,
                # The year is resolved once, so the project and its record always agree.
                extra_context=set_unused(answers) | {"copyright_year": resolved["copyright_year"]},
                output_dir=str(output_dir),
                default_config={"replay_dir": folder},  # type: ignore[arg-type]
            )
        )
    record = {
        "answers": {name: value for name, value in resolved.items() if not name.startswith("_")},
        "template_version": resolved["_template_version"],
        "template_commit": template_commit(),
    }
    text = json.dumps(record, indent=2, ensure_ascii=False)
    (project / ".template-answers.json").write_text(text + "\n", encoding="utf-8")
    return project


def main() -> int:
    """Validate the answers and generate the project."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path, required=True, help="JSON file with the options")
    parser.add_argument("--output-dir", type=Path, default=Path(), help="parent of the new project")
    parser.add_argument("--dry-run", action="store_true", help="validate without generating")
    arguments = parser.parse_args()
    output_dir = arguments.output_dir.expanduser().resolve()
    try:
        answers = read_answers(arguments.answers)
        schema = json.loads((TEMPLATE / "answers.schema.json").read_text(encoding="utf-8"))
        if problems := list(dict.fromkeys(find_problems(answers, schema))):
            raise AnswersError("\n".join(problems))
        resolved = complete_answers(answers)
        check_names(resolved)
        check_combination(resolved)
        check_copyright(resolved)
        project = output_dir / resolved["__repo_name"]
        if project.exists():
            raise AnswersError(f"project_name: {project} already exists; nothing was changed")
        if arguments.dry_run:
            print(f"The answers are valid. The project would be created in {project}")
            return 0
        print(generate(answers, resolved, output_dir))
    except (AnswersError, CookiecutterException, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
