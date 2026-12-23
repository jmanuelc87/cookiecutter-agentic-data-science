"""Stop before writing files if the package name cannot work."""

import keyword
import sys

MODULE_NAME = "{{ cookiecutter.__module_name }}"
RESERVED = {{cookiecutter._reserved_module_names}}


def problem(name: str) -> str | None:
    """Explain why a name cannot be used for the package, if it cannot."""
    if not name.isascii() or not name.isidentifier():
        return "is not a valid Python identifier; start project_name with a letter"
    if keyword.iskeyword(name) or keyword.issoftkeyword(name):
        return "is a Python keyword"
    if name in RESERVED or name in sys.stdlib_module_names:
        return "clashes with a project folder, a dependency or the standard library"
    return None


if message := problem(MODULE_NAME):
    print(f"project_name: the package name '{MODULE_NAME}' {message}.", file=sys.stderr)
    raise SystemExit(1)
