# Agentic Data Science Template

A [Cookiecutter](https://cookiecutter.readthedocs.io/) template that creates machine learning projects for AI agents and
people: classification, regression, forecasting, anomaly detection and clustering. A new project already trains,
evaluates and documents a small model on synthetic data. It contains written instructions for the agent, or person, who
adapts it to real data.

**Documentation:** <https://jmanuelc87.github.io/cookiecutter-agentic-data-science/>

## Quickstart

You need [uv](https://docs.astral.sh/uv/), Git and Make, on macOS with Apple Silicon or Linux x86_64.

```bash
git clone https://github.com/jmanuelc87/cookiecutter-agentic-data-science.git
cd cookiecutter-agentic-data-science
```

**With an AI agent:** open this folder in your coding agent and describe the project you want. The agent follows
`AGENTS.md`.

**With the command line:** copy the example answers, edit them and generate the project.

```bash
cp examples/customer-churn/answers.json ../answers.json
uv run scripts/generate.py --answers ../answers.json --dry-run --output-dir ..
uv run scripts/generate.py --answers ../answers.json --output-dir ..
```

Then run the new project:

```bash
cd ../customer-churn
make setup
make check
make pipeline
```

Next, fill in `project_brief.yaml` and work through `CUSTOMIZE.md` in the new project.

`answers.schema.json` has the exact rules for each option, and `AGENTS.md` explains them.

## Examples

Each one has a request to paste, the answers and a completed project brief:

- [Customer churn](examples/customer-churn/): the simplest start
- [Store sales](examples/store-sales/): a neural network, with an optional GPU
- [Customer segments](examples/customer-segments/): the smallest project

The `.json` files in `examples/` are starting answers for each task.
[All options](docs/all-options.md#task) compares the tasks.

## Contribute

See [Contributing](docs/contributing.md) for the setup, the tests and how to add an option.

```bash
uv run pytest -n auto   # fast tests
make site               # build the documentation site
```

## Credits and license

The project structure follows
[Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/). This project is not affiliated with it.

This repository has no license file yet. The `license` option applies only to the projects you generate.
