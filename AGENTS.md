# Instructions for agents

This repository is a Cookiecutter template. Use it to generate a tabular machine learning project,
then work inside the new project.

## Generate a project

1. Turn the user's request into an `answers.json` file outside this repository. Start from
 `examples/answers.json`. Only `project_name` is required; other options use their default.
2. Check it: `uv run scripts/generate.py --answers <file> --dry-run`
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


Forecasting, image or text models, serving, Docker and hyperparameter sweeps are not supported. Tell
the user if the request needs them.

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
- `cookiecutter.json` and `answers.schema.json` must stay in sync.
- See "Add an option" in `README.md`.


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

### 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:

- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:

- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:

- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:

- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:

```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```