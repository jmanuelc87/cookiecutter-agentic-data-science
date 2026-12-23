"""Remove the files that the chosen options do not need."""

import shutil
from pathlib import Path

MODULE = Path("{{ cookiecutter.__module_name }}")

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
