# Contributing

Report problems and ideas in the
[issues on GitHub](https://github.com/jmanuelc87/cookiecutter-agentic-data-science/issues). For a larger change, open
an issue first, so that nobody works on something that does not fit.

## Set up

You need the same tools as for [using the template](index.md#quickstart).

```bash
git clone https://github.com/jmanuelc87/cookiecutter-agentic-data-science.git
cd cookiecutter-agentic-data-science
uv sync
```

| Path | Content |
|---|---|
| `cookiecutter.json` | the options and their questions |
| `answers.schema.json` | the rules for each option |
| `scripts/generate.py` | checks the answers and generates a project |
| `hooks/` | checks before, and cleaning after, the generation |
| `{{ cookiecutter.__repo_name }}/` | the files of the generated projects |
| `examples/` | example answers, and the cases on this site |
| `docs/` | this site |

## Run the tests

```bash
uv run pytest -n auto
uv run ruff check .
uv run ruff format --check .
```

These fast tests generate projects for all combinations of the main options, but do not install them. One test
needs the internet, to look up PyTorch versions.

The full tests install projects and run their commands. They download several gigabytes the first time:

```bash
uv run pytest -m full -n 4
```

GitHub runs the fast tests for every change, and the full tests on `main` and on demand. Do not weaken or skip a test
to make it pass.

## Add an option

1. Add the variable to `cookiecutter.json`, with the default first and its text in `__prompts__`.
2. Add the same values and default to `answers.schema.json`, and to `examples/answers.json`.
3. Use the option in the project files with `{% if %}` blocks. A tag alone on a line leaves no
   blank line. List files that only this option needs in `hooks/post_gen_project.py`.
4. In `tests/helpers.py`, add it to `OPTIONS` and choose its values in `full_combinations`. In
   `tests/test_generated.py`, add its files, and the words that must not appear without it.
5. Describe it in `AGENTS.md`, in `docs/all-options.md`, and in the project's `AGENTS.md`, `README.md` and docs.
6. Increase `_template_version` in `cookiecutter.json` and `version` in `pyproject.toml`.
7. Run `make site` and commit `docs/generated/`. Then run the fast and full tests.

To add a value to an existing option, follow the same steps.

### Add a task

A task, such as forecasting, is a value of the `task` option, but it changes more files than most values:

- `project_brief.yaml` and `brief.py`: the facts and the metrics
- `evaluation.py`: splits, metrics and baselines
- `dataset.py`: the synthetic data, which needs a pattern that a model can learn
- `modeling/` and `plots.py`: models, figures and error analysis for every framework
- `configs/`, the data dictionary, the model card and the tests

The guardrail tests must also work for the new task. Open an issue before you start.

### Add a license

1. Download the official text, unchanged, to the `licenses/` folder of the project files, as `<value>.txt`. Add its
   address, pinned to a version if possible, the date and the checksum to `sources.json`.
2. Add the value to `license` and its prompt in `cookiecutter.json`, and to `answers.schema.json`. Add its name to
   `__license_name`, and its SPDX identifier, or a `LicenseRef-` one, to `__license_id`.
3. The post-generation hook replaces lines that start with `Copyright (c) `. Check that this is right for the new
   text.
4. If the project's README needs more information, as for Apache 2.0, add it there with an `if` block.
5. In `tests/helpers.py`, add it to `LICENSES`, and adapt the rotation. In `tests/test_generated.py`, add the words
   that must not appear without it.
6. Describe it in `AGENTS.md` and `docs/all-options.md`, increase the version, run `make site` and run all tests.

## Change the PyTorch version

`_torch_version` and `_cuda_index` in `cookiecutter.json` belong together. Change both, then run the tests. One of
them checks that the lockfile works for every platform and Python version.

## Change this site

```bash
make site
make site-serve
```

`make site` creates `docs/generated/`, builds the site and checks its links. `make site-serve` shows it at the
address it prints.

- Do not edit files in `docs/generated/`. `scripts/build_docs.py` creates them from the options and from projects that
  it really generates. Commit them together with your change; a test fails if they are out of date.
- The examples are stored in `examples/<name>/`, and the pages include them. Change them there.
- Use only standard Markdown extensions, no plugins.

## Commit messages

Use [conventional commits](https://www.conventionalcommits.org/) with fewer than 250 characters, such as
`fix: reject an empty project name`. The types are `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore` and
`perf`.
