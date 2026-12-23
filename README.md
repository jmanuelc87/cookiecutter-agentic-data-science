# Agent-friendly data science template

A [Cookiecutter](https://cookiecutter.readthedocs.io/) template for tabular machine learning projects.
An AI agent, or a person, first chooses validated options, then writes the project-specific code in
clearly marked places.

A new project already works: it trains, evaluates and documents a small model on synthetic data,
without accounts, servers or real data.

| Choice | Options |
|---|---|
| Task | classification, regression |
| Framework | scikit-learn, PyTorch |
| Experiment tracking | MLflow, Weights & Biases |
| Data versioning | DVC, or Make alone |
| Documentation site | MkDocs, or none |
| License | none, MIT, Apache 2.0, MIT + No Claude 1.0 |

## Generate a project

You need [uv](https://docs.astral.sh/uv/), Git and Make, on macOS with Apple Silicon or Linux x86_64.

```bash
uv run scripts/generate.py --answers examples/answers.json --output-dir ..
cd ../customer-churn
make setup
make check
make pipeline
```

Copy `examples/answers.json` and change it for your own project. `AGENTS.md` explains each option. The
wrapper rejects unknown options, invalid values and template syntax, and never overwrites a folder. Add
`--dry-run` to check the answers without generating. The new project records its options in
`.template-answers.json`.

To answer questions interactively instead, run `uvx cookiecutter <path to this repository>`. This
skips the wrapper's checks and does not write `.template-answers.json`.

`examples/answers.json` grants no license; `examples/answers-with-license.json` has one.

## Choose a license

| `license` | License | In `pyproject.toml` |
|---|---|---|
| `none` (default) | No license granted | classifier `Private :: Do Not Upload` |
| `MIT` | MIT License | `MIT` |
| `Apache-2.0` | Apache License 2.0 | `Apache-2.0` |
| `MITNC-1.0` | MIT + No Claude License 1.0 | `LicenseRef-MITNC-1.0` |

- `none` creates no `LICENSE` file, and gives others no permission to use, change or share the project.
- `MIT` permits use, changes and sharing. Copies keep the copyright and license notice.
- `Apache-2.0` permits the same and has an explicit patent license. Copies keep the license and notices,
  and state changes.
- `MITNC-1.0` gives MIT-style permissions to everyone except Anthropic, PBC and the related parties
  defined in its Section 2. Copies and derived work keep the copyright, license notice and Section 2. It
  is not a non-commercial license, and it is not OSI-approved.

`copyright_holder` defaults to `author_name`, and `copyright_year` to the current year. Every license
except `none` needs a real holder name. The project's `LICENSE`, `pyproject.toml`, README, model card
and site footer all show the choice.

The official texts are in `{{ cookiecutter.__repo_name }}/licenses/`. `sources.json` records where each
one came from, when, and its SHA-256 checksum. Generation needs no network access.

## Customize a project

1. Fill in `project_brief.yaml`: the target, the metric, the split strategy and what may leave the
   machine. Set `status: ready`; validation then fails while demo values remain.
2. Work through `CUSTOMIZE.md`. It lists every `AGENT:EXTEND` marker with its goal, files, constraints
   and the command that proves it is done.
3. Run `make check` after each task and `make pipeline` at the end.

Agents follow the project's own `AGENTS.md`. Guardrail tests check for leakage, test set use and
missing baselines.

## PyTorch and GPUs

One `uv.lock` covers macOS with MPS, Linux with the CPU build, and Linux with CUDA. On a Lightning.ai
Studio, run `make setup-gpu` and `make gpu-check` instead of `make setup`. Windows and Intel Macs are
not supported.

The PyTorch version and CUDA index are `_torch_version` and `_cuda_index` in `cookiecutter.json`.
Change them together, then run the tests: one checks that the lockfile resolves for every platform and
Python version.

## Develop the template

```bash
uv run pytest -n auto          # fast: generates and checks all 32 combinations, with rotating licenses
uv run pytest -m full -n 4     # full: installs 8 projects and runs their commands
```

One fast test needs network access, to resolve PyTorch. CI runs the fast tests on every change, and
the full tests on `main` and on demand.

### Add an option

1. Add the variable to `cookiecutter.json`, default first, with its text in `__prompts__`.
2. Add the same values and default to `answers.schema.json`, and to `examples/answers.json`.
3. Use the option in `{{ cookiecutter.__repo_name }}/` with `{% if %}` blocks. A tag alone on a line
   leaves no blank line. List files that only this option needs in `hooks/post_gen_project.py`.
4. In `tests/helpers.py`, add it to `OPTIONS` and choose its values in `full_combinations`. In
   `tests/test_generated.py`, add its files, and the words that must not appear without it.
5. Describe it in `AGENTS.md`, and in the project's `AGENTS.md`, `README.md` and docs.
6. Increase `_template_version`, and `version` in `pyproject.toml`. Run the fast and full tests.

To add a value to an existing option, follow the same steps.

### Add a license

1. Download the official text, unchanged, to `{{ cookiecutter.__repo_name }}/licenses/<value>.txt`. Add its
   URL, pinned to a version if possible, the date and the checksum to `sources.json`.
2. Add the value to `license` and its prompt in `cookiecutter.json`, and to `answers.schema.json`. Add its
   name to `__license_name`, and its SPDX identifier, or a `LicenseRef-` one, to `__license_id`.
3. The post-generation hook replaces lines that start with `Copyright (c) `. Check that this is right for
   the new text.
4. If the README needs more information, as for Apache 2.0, add it there with an `{% if %}` block.
5. In `tests/helpers.py`, add it to `LICENSES`, and adapt the rotation. In `tests/test_generated.py`, add
   the words that must not appear without it.
6. Describe it in `AGENTS.md` and above, increase the version, and run all tests.

## Relation to Cookiecutter Data Science

The layout and conventions follow
[Cookiecutter Data Science](https://github.com/drivendataorg/cookiecutter-data-science) v2, but no
files were copied from it and its `ccds` package is not needed. The main differences:

- One fixed toolset (uv, ruff, pytest, mypy) instead of a choice, so agents get exact commands.
- A working example pipeline with evaluation, tracking and tests, instead of stubs.
- `configs/`, `project_brief.yaml`, `CUSTOMIZE.md` and `AGENTS.md` are new.
- Data, models and tracking files are ignored by content, so DVC pointer files can be committed.
