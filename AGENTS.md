# Instructions for agents

This repository is a Cookiecutter template for machine learning projects. Generate one and work in it.

## Generate a project

1. Turn the user's request into an `answers.json` file outside this repository. Start from
 the example of the task in `examples/`. Only `project_name` is required; other options have defaults.
2. Check it: `uv run scripts/generate.py --answers <file> --output-dir .. --dry-run`
3. Generate: `uv run scripts/generate.py --answers <file> --output-dir ..`

The wrapper prints the path of the new project. If it fails, the message names the wrong field and
its valid values. Do not call `cookiecutter` directly: it ignores misspelled options.
If the request does not settle an option, use the default and tell the user what you assumed.

## Options

The first value is the default. `answers.schema.json` has the exact rules.

| Option            | Values                         | Meaning                                                                     |
| ----------------- | ------------------------------ | --------------------------------------------------------------------------- |
| `project_name`    | text                           | Plain words, starting with a letter. Folder and package names come from it. |
| `description`     | text                           | One sentence, on one line.                                                  |
| `author_name`     | text                           | A person or a team.                                                         |
| `github_owner`    | empty, `@user`, `@org/team`    | Code owner of the protected evaluation files.                               |
| `python_version`  | `3.12`, `3.13`, `3.14`         | Python version of the project.                                              |
| `task`            | `classification`, `regression`, `forecasting`, `anomaly_detection`, `clustering` | See "Choose a task". |
| `framework`       | `sklearn`, `pytorch`           | Prefer `sklearn`; `pytorch` only on request, and not for `clustering`. |
| `tracking`        | `mlflow`, `wandb`              | `mlflow` is local. `wandb` starts offline; sharing runs needs an account.   |
| `data_versioning` | `dvc`, `none`                  | `dvc` versions data and caches steps. With `none`, Make runs the steps.     |
| `docs`            | `mkdocs`, `none`               | Documentation site with API reference and results.                          |
| `license`         | `none`, `MIT`, `Apache-2.0`, `MITNC-1.0` | License of the project. See "License" below.                      |
| `copyright_holder` | text                          | A person or an organization. If missing, `author_name` is used.             |
| `copyright_year`  | four digits, as text           | If missing, the current year is used.                                       |

Image or text models, several targets or labels per row, probabilistic forecasts, anomalies within
sequences, serving, Docker and hyperparameter sweeps are not supported. Say so if the request needs them.

## Choose a task

| The user wants to | `task` |
|---|---|
| predict a category for each row | `classification` |
| predict a number for each row | `regression` |
| predict future values of something measured over time | `forecasting` |
| find unusual rows, with few or no labels | `anomaly_detection` |
| discover groups without predefined labels | `clustering` |

- Fraud or failures with plenty of reliable labels are usually `classification`.
- Dates do not make it `forecasting`. For separate cases, use `classification` or `regression` with a
  `time` split.
- If the groups are already defined, use `classification`, not `clustering`.
- If two tasks fit, ask the user, because the task cannot be changed after generation.
- Describe anomalies without labels, and clusters, as findings to review, not proven facts.

## License

Ask the user which license they want if they did not say. If they cannot be asked, use `none` and
report it. Never choose or recommend a license. Describe the options with these facts:

| | `none` | `MIT` | `Apache-2.0` | `MITNC-1.0` |
|---|---|---|---|---|
| Others may use, change and share it | no permission granted | yes | yes | yes, except excluded parties |
| Commercial use | no permission granted | yes | yes | yes, except excluded parties |
| Explicit patent license | no | no | yes | no |
| OSI-approved open source | no | yes | yes | no |
| Must travel with copies | not applicable | copyright and license notice | license, notices and a statement of changes | copyright, license notice and Section 2, also for derived work |

- `MITNC-1.0` is MIT + No Claude License 1.0. Its Section 2 excludes Anthropic, PBC and related parties.
- None of the options is a non-commercial license. If the user asks for one, say so, and do not
  substitute `MITNC-1.0`.
- If the user writes "MITNC" or "MIT NC", confirm that they mean MIT + No Claude.
- For legal questions, point to `{{ cookiecutter.__repo_name }}/licenses/` and suggest a lawyer.

## Next steps

In the new project:

1. Run `make setup`, `make check` and `make pipeline`. They work on synthetic data. On a Lightning.ai
 GPU machine, use `make setup-gpu` instead of `make setup`, then run `make gpu-check`.
2. Read the project's `AGENTS.md` and follow its workflow. Ask the user for the facts in
 `project_brief.yaml`; never invent them.
3. Tell the user the project path, the chosen options and your assumptions.

## Change the template

- Project files are in `{{ cookiecutter.__repo_name }}/`. They contain Jinja, so formatters and
linters skip them. Check the generated projects instead.
- Code of one task is in `templates/tasks/<task>/`, shared code in `templates/common/`.
- Every option value must leave no trace in projects that did not choose it.
- Never edit the license texts in `licenses/`; they are official copies with recorded checksums.
- `cookiecutter.json` and `answers.schema.json` must stay in sync. See "Add an option" and "Add a task" in `docs/contributing.md`.
- `docs/` and `mkdocs.yml` are the template's public site. Never edit `docs/generated/`; run `make site` and commit it.

| Command                                                  | Purpose                              |
| -------------------------------------------------------- | ------------------------------------ |
| `uv run pytest -n auto`                                  | fast tests of all 72 combinations    |
| `uv run pytest -m full -n 4`                             | full tests: install and run projects |
| `uv run ruff check .` and `uv run ruff format --check .` | style                                |

Do not weaken or skip a test to make it pass.

## Commits

Always write messages under 250 characters and use conventional commits.

Permitted Commits Types:

- feat: New Features
- fix: Bug Corrections
- docs: Changes in documentation
- style: Changes in style
- refactor: Code refactor
- test: Add or modify tests
- chore: Maintenance tasks
- perf: Performance Tasks

## Behavioral Guidelines

Read and follow [docs/agent-guidelines.md](docs/agent-guidelines.md) before changing anything here.
