# Instructions for agents

This repository is a Cookiecutter template. Use it to generate a tabular machine learning project,
then work inside the new project.

## Generate a project

1. Turn the user's request into an `answers.json` file outside this repository. Start from
 `examples/answers.json`. Only `project_name` is required; other options use their default.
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
| `task`            | `classification`, `regression` | Predict a category or a number.                                             |
| `framework`       | `sklearn`, `pytorch`           | Prefer `sklearn`. Use `pytorch` only if the user asks for it.               |
| `tracking`        | `mlflow`, `wandb`              | `mlflow` is local. `wandb` starts offline; sharing runs needs an account.   |
| `data_versioning` | `dvc`, `none`                  | `dvc` versions data and caches steps. With `none`, Make runs the steps.     |
| `docs`            | `mkdocs`, `none`               | Documentation site with API reference and results.                          |
| `license`         | `none`, `MIT`, `Apache-2.0`, `MITNC-1.0` | License of the project. See "License" below.                      |
| `copyright_holder` | text                          | A person or an organization. If missing, `author_name` is used.             |
| `copyright_year`  | four digits, as text           | If missing, the current year is used.                                       |


Forecasting, image or text models, serving, Docker and hyperparameter sweeps are not supported. Tell
the user if the request needs them.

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
- For questions about legal effects, point to the license text in
  `{{ cookiecutter.__repo_name }}/licenses/` and suggest a lawyer.

## Next steps

In the new project:

1. Run `make setup`, `make check` and `make pipeline`. They work on synthetic data. On a Lightning.ai
 GPU machine, use `make setup-gpu` instead of `make setup`, then run `make gpu-check`.
2. Read the project's `AGENTS.md` and follow its workflow. Ask the user for the facts in
 `project_brief.yaml`; never invent the target, metric or split strategy.
3. Tell the user the project path, the chosen options and your assumptions.

## Change the template

- Project files are in `{{ cookiecutter.__repo_name }}/`. They contain Jinja, so formatters and
linters skip them. Check the generated projects instead.
- Every option value must leave no trace in projects that did not choose it.
- Never edit the license texts in `licenses/`; they are official copies with recorded checksums.
- `cookiecutter.json` and `answers.schema.json` must stay in sync.
- See "Add an option" in `docs/contributing.md`.
- `docs/` and `mkdocs.yml` are the public site of the template. Never edit `docs/generated/`; run
  `make site` and commit the result.


| Command                                                  | Purpose                              |
| -------------------------------------------------------- | ------------------------------------ |
| `uv run pytest -n auto`                                  | fast tests of all 32 combinations    |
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
