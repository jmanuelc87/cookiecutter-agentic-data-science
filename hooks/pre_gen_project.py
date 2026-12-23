"""Stop before writing files if the options cannot work."""

import keyword
import sys

MODULE_NAME = "{{ cookiecutter.__module_name }}"
RESERVED = {{cookiecutter._reserved_module_names}}
DATA_TYPE = "{{ cookiecutter.data_type }}"
TASK = "{{ cookiecutter.task }}"
FRAMEWORK = "{{ cookiecutter.framework }}"
RESOURCES = ["{{ cookiecutter.input_resource }}", "{{ cookiecutter.output_resource }}"]
LICENSE = "{{ cookiecutter.license }}"
# Rendering a list gives a Python literal, whatever quotes the text contains.
HOLDER, YEAR = {{[cookiecutter.copyright_holder, cookiecutter.copyright_year]}}
PLACEHOLDERS = {{cookiecutter._placeholder_holders}}


def problem(name: str) -> str | None:
    """Explain why a name cannot be used for the package, if it cannot."""
    if not name.isascii() or not name.isidentifier():
        return "is not a valid Python identifier; start project_name with a letter"
    if keyword.iskeyword(name) or keyword.issoftkeyword(name):
        return "is a Python keyword"
    if name in RESERVED or name in sys.stdlib_module_names:
        return "clashes with a project folder, a dependency or the standard library"
    return None


def combination_problem() -> str | None:
    """Explain why the options do not fit together, if they do not."""
    if TASK == "r2r":
        if "none" in RESOURCES:
            return "input_resource, output_resource: both are required for r2r"
        if DATA_TYPE != "none":
            return "data_type: must be none for r2r, which has input_resource and output_resource"
        if FRAMEWORK != "pytorch":
            return "framework: r2r is only available with pytorch"
        return None
    if RESOURCES != ["none", "none"]:
        return "input_resource, output_resource: only for the task r2r; use none"
    if DATA_TYPE == "none":
        return "data_type: none is only for the task r2r"
    if DATA_TYPE != "tabular" and TASK == "forecasting":
        return "task: forecasting is only available for tabular data; regression is the closest"
    if DATA_TYPE in ("image", "audio") and FRAMEWORK != "pytorch":
        return f"framework: {DATA_TYPE} data is only available with pytorch"
    if DATA_TYPE == "tabular" and TASK == "clustering" and FRAMEWORK != "sklearn":
        return "framework: clustering of tabular data is only available with sklearn"
    return None


def copyright_problem(holder: str, year: str) -> str | None:
    """Explain why the copyright line cannot be used, if it cannot."""
    if len(year) != 4 or not (year.isascii() and year.isdigit()):
        return "copyright_year: must have four digits"
    if len(holder.strip().splitlines()) > 1:
        return "copyright_holder: must be on one line"
    if LICENSE != "none" and holder.strip("<>[]{} ").casefold() in PLACEHOLDERS:
        return f"copyright_holder: the license {LICENSE} needs the name of the copyright holder"
    return None


if message := combination_problem():
    print(f"{message}.", file=sys.stderr)
    raise SystemExit(1)
if message := problem(MODULE_NAME):
    print(f"project_name: the package name '{MODULE_NAME}' {message}.", file=sys.stderr)
    raise SystemExit(1)
if message := copyright_problem(HOLDER, YEAR):
    print(f"{message}.", file=sys.stderr)
    raise SystemExit(1)
