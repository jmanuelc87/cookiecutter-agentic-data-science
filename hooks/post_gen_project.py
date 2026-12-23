"""Write the license and remove the files that the chosen options do not need."""

import shutil
from pathlib import Path

MODULE = Path("{{ cookiecutter.__module_name }}")
LICENSE = "{{ cookiecutter.license }}"
LICENSE_TEXTS = Path("licenses")
# Rendering a list gives a Python literal, whatever quotes the text contains.
[COPYRIGHT] = {{[cookiecutter.__copyright]}}

if LICENSE != "none":
    # Only the copyright line of the official text changes. Apache 2.0 has no such line.
    lines = (LICENSE_TEXTS / f"{LICENSE}.txt").read_bytes().splitlines(keepends=True)
    notice = f"{COPYRIGHT}\n".encode()
    text = b"".join(notice if line.startswith(b"Copyright (c) ") else line for line in lines)
    Path("LICENSE").write_bytes(text)
shutil.rmtree(LICENSE_TEXTS)

UNUSED = {
    "no DVC": (
        "{{ cookiecutter.data_versioning }}" != "dvc",
        ["dvc.yaml", ".dvcignore", ".dvc"],
    ),
    "no code owner": (
        "{{ cookiecutter.github_owner }}" == "",
        [".github/CODEOWNERS"],
    ),
    "no PyTorch": (
        "{{ cookiecutter.framework }}" != "pytorch",
        [MODULE / "modeling" / "network.py", "tests/test_network.py"],
    ),
    "tabular data": (
        "{{ cookiecutter.data_type }}" == "tabular",
        [MODULE / "samples.py"],
    ),
    "no network for files": (
        "{{ cookiecutter.data_type }}" == "tabular" or "{{ cookiecutter.framework }}" != "pytorch",
        [
            MODULE / "modeling" / "encoder.py",
            MODULE / "modeling" / "pretrained.py",
            "tests/test_encoder.py",
            "tests/test_pretrained.py",
        ],
    ),
    "no MkDocs": (
        "{{ cookiecutter.docs }}" != "mkdocs",
        ["mkdocs.yml", "docs", MODULE / "docs_results.py", "tests/test_docs_results.py"],
    ),
}

for is_unused, paths in UNUSED.values():
    for path in map(Path, paths if is_unused else []):
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
