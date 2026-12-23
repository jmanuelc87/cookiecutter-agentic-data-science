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

RESOURCES = {"{{ cookiecutter.input_resource }}", "{{ cookiecutter.output_resource }}"} - {"none"}
IS_R2R = "{{ cookiecutter.task }}" == "r2r"
PRETRAINED_PAIRS = ("T2T", "I2T", "A2T", "T2I")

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
        "{{ cookiecutter.data_type }}" in ("tabular", "none"),
        [MODULE / "samples.py"],
    ),
    "no network for files": (
        "{{ cookiecutter.data_type }}" == "tabular" or "{{ cookiecutter.framework }}" != "pytorch",
        [MODULE / "modeling" / "encoder.py"],
    ),
    "no test of the encoder alone": (
        IS_R2R
        or "{{ cookiecutter.data_type }}" == "tabular"
        or "{{ cookiecutter.framework }}" != "pytorch",
        ["tests/test_encoder.py"],
    ),
    "no pretrained models": (
        "{{ cookiecutter.data_type }}" == "tabular"
        or "{{ cookiecutter.framework }}" != "pytorch"
        or (IS_R2R and "{{ cookiecutter.__r2r_pair }}" not in PRETRAINED_PAIRS),
        [MODULE / "modeling" / "pretrained.py", "tests/test_pretrained.py"],
    ),
    "not r2r": (
        not IS_R2R,
        [
            *(MODULE / f"{name}.py" for name in ("files", "resources", "review", "synthetic")),
            MODULE / "modeling" / "decoder.py",
            "tests/test_review.py",
        ],
    ),
    **{
        f"no {name}": (name not in RESOURCES, [MODULE / f"{name}.py"])
        for name in ("text", "image", "audio")
    },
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
