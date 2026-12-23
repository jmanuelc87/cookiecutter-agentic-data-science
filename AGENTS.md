# Instructions for agents

This repository is a Cookiecutter template for machine learning projects. Generate one and work in it.

## Generate a project

1. Turn the user's request into an `answers.json` file outside this repository. Start from the example of the task or data
   type in `examples/`. Only `project_name` is required; other options have defaults.
2. Check it: `uv run scripts/generate.py --answers <file> --output-dir .. --dry-run`
3. Generate: `uv run scripts/generate.py --answers <file> --output-dir ..`

The wrapper prints the path of the project, or names the wrong field and its valid values. Do not call `cookiecutter` directly: it ignores misspelled options. If the request does not settle an option, use the default and say so.

## Options

The first value is the default. `answers.schema.json` has the exact rules.

| Option            | Values                         | Meaning                                                                     |
| ----------------- | ------------------------------ | --------------------------------------------------------------------------- |
| `project_name`    | text                           | Plain words, starting with a letter. Folder and package names come from it. |
| `description`, `author_name` | text                | One sentence, on one line; a person or a team. |
| `github_owner`    | empty, `@user`, `@org/team`    | Code owner of the protected evaluation files.                               |
| `python_version`  | `3.12`, `3.13`, `3.14`         | Python version of the project.                                              |
| `data_type`       | `tabular`, `image`, `text`, `audio`, `none` | What each example is. See "Choose a data type". `none` only for `r2r`. |
| `task`            | `classification`, `regression`, `forecasting`, `anomaly_detection`, `clustering`, `r2r` | See "Choose a task". |
| `input_resource`, `output_resource` | `none`, `text`, `image`, `audio` | Only for `r2r`, which needs both. See "Resource to resource". |
| `framework`       | `sklearn`, `pytorch`           | Prefer `sklearn`; `pytorch` on request and for `image`, `audio` and `r2r`. |
| `tracking`        | `mlflow`, `wandb`              | `mlflow` is local. `wandb` starts offline; sharing runs needs an account.   |
| `data_versioning` | `dvc`, `none`                  | `dvc` versions data and caches steps. With `none`, Make runs the steps.     |
| `docs`            | `mkdocs`, `none`               | Documentation site with API reference and results.                          |
| `license`         | `none`, `MIT`, `Apache-2.0`, `MITNC-1.0` | License of the project. See "License" below.                      |
| `copyright_holder`, `copyright_year` | text; four digits, as text | A person or an organization. If missing, `author_name` and the current year are used. |

Not supported: several data types in one project except for one `r2r` pair, several targets or labels per example, object detection, segmentation, OCR,
face or speaker identification, chat, preference training, video, long audio or documents, probabilistic forecasts, anomalies within sequences,
serving, Docker, sweeps. If the request needs one, say so; do not generate a project that only looks suitable.

## Choose a data type

| The data is mainly | `data_type` | Tasks | `framework` |
|---|---|---|---|
| a table, also with one free-text column, or features already calculated from images or audio | `tabular` | all | `sklearn`; `pytorch` except for `clustering` |
| text that holds most of the information | `text` | all except `forecasting` | `sklearn`; `pytorch` on request or if a simple model is not good enough |
| images, or recordings | `image`, `audio` | all except `forecasting` | `pytorch` |

Fully tested: `tabular` `classification` and `forecasting` with `sklearn`, `audio` `regression`, `image`
`anomaly_detection`, `text` `clustering` with `sklearn`, and `r2r` T2I, I2A and A2T. After generating any other, run `make setup`, `make check` and `make pipeline` before you customize the project, and report a failure.

## Choose a task

| The user wants to | `task` |
|---|---|
| predict a category for each row | `classification` |
| predict a number for each row | `regression` |
| predict future values of something measured over time | `forecasting` |
| find unusual rows, with few or no labels | `anomaly_detection` |
| discover groups without predefined labels | `clustering` |
| create a new text, image or sound from another one | `r2r` |

- Fraud or failures with plenty of reliable labels, and groups that are already defined, are `classification`. Dates do not make it `forecasting`: for separate cases, use `classification` or `regression` with a `time` split.
- If two tasks fit, ask the user, because the task cannot be changed after generation.
- Describe anomalies without labels, and clusters, as findings to review, not proven facts.

## Resource to resource

`r2r` learns one pair in one direction from paired examples. Leave out `data_type`, and set both resources.

| Input ↓ / output → | text | image | audio |
|---|---|---|---|
| text | T2T: translate a sentence | T2I: draw what a text describes | T2A: play the sound that a text names |
| image | I2T: write a caption | I2I: remove noise from a scan | I2A: make a sound that fits a picture |
| audio | A2T: transcribe a recording | A2I: draw what a sound stands for | A2A: remove noise from a recording |

- If the output is a fixed label or a number, use `classification` or `regression`, not `r2r`.
- Without paired examples, this template cannot train the model: say so.
- Tell the user that useful results usually need a pretrained model and a GPU. Only T2T, I2T, A2T and T2I support one. Models trained from scratch are for tests and small, simple domains.
- Never help to imitate a person without documented consent, or to hide that an output is generated.

## License

Ask the user which license they want if they did not say. If they cannot be asked, use `none` and report it. Never choose or recommend a license. Describe the options with these facts:

| | `none` | `MIT` | `Apache-2.0` | `MITNC-1.0` |
|---|---|---|---|---|
| Others may use, change and share it | no permission granted | yes | yes | yes, except excluded parties |
| Commercial use | no permission granted | yes | yes | yes, except excluded parties |
| Explicit patent license | no | no | yes | no |
| OSI-approved open source | no | yes | yes | no |
| Must travel with copies | not applicable | copyright and license notice | license, notices and a statement of changes | copyright, license notice and Section 2, also for derived work |

- `MITNC-1.0` is MIT + No Claude License 1.0. Its Section 2 excludes Anthropic, PBC and related parties. If the user writes "MITNC" or "MIT NC", confirm that they mean it.
- None of the options is a non-commercial license. If the user asks for one, say so; do not substitute `MITNC-1.0`.
- For legal questions, point to `{{ cookiecutter.__repo_name }}/licenses/` and suggest a lawyer.

## Next steps

1. In the new project, run `make setup`, `make check` and `make pipeline`. They work on synthetic data. On a Lightning.ai GPU machine, use `make setup-gpu` instead, then `make gpu-check`.
2. Read its `AGENTS.md` and follow the workflow. Ask the user for the facts in `project_brief.yaml`; never invent them.
3. Tell the user the project path, the chosen options and your assumptions.

## Change the template

- Project files, in `{{ cookiecutter.__repo_name }}/`, contain Jinja, so formatters skip them. Check generated projects.
- `templates/tasks/<task>/`, `templates/data/<type>/`: code of one option. `common/` and `data/media/`: shared code.
- Every option value must leave no trace in projects that did not choose it. `cookiecutter.json` and `answers.schema.json` must stay in sync. See `docs/contributing.md`.
- Never edit the license texts in `licenses/`; they are official copies with recorded checksums.
- `docs/` and `mkdocs.yml` are the template's public site. Never edit `docs/generated/`; run `make site` and commit it.
- Run tests only through the `test-runner` subagent (`.claude/agents/`). It uses `uv run scripts/run_tests.py` with `--suite fast` (all 34 combinations), `--suite focused` (single features, no training), `--suite full --project <name>` (train one of eight projects) or `--test <id>`. Give it the exact commands and targets, then compare its summary with `result.json`. Without subagents, run the same command and read only `result.json`.
- `uv run scripts/full_test.py --help` trains any other combination.
- Style: `uv run ruff check .` and `uv run ruff format --check .`

Do not weaken or skip a test to make it pass.

## Commits

Always write messages under 250 characters and use conventional commits. Permitted types: `feat` (new features), `fix` (bug corrections), `docs`, `style`, `refactor`, `test` (add or modify tests), `chore` (maintenance) and `perf`.

## Behavioral Guidelines

Read and follow [docs/agent-guidelines.md](docs/agent-guidelines.md) before changing anything here.
