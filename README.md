# Agentic Data Science Template

A [Cookiecutter](https://cookiecutter.readthedocs.io/) template that creates machine learning projects for AI agents and
people: classification, regression, forecasting, anomaly detection and clustering, for tables, images, text or audio. A
new project already trains,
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
- [Support messages](examples/support-messages/): text in two languages
- [Part defects](examples/part-defects/): photos, with few known defects

The `.json` files in `examples/` are starting answers for each task and data type.
[All options](docs/all-options.md#task) compares the tasks.

## Data types

Each project has one data type and one task, with one label, number, score or group for each example.

| `data_type` | `sklearn` | `pytorch` |
|---|---|---|
| `tabular` | all five tasks | all except clustering |
| `text` | all except forecasting | all except forecasting |
| `image` | not available | all except forecasting |
| `audio` | not available | all except forecasting |

**Fully tested**, which means installed, trained and every command run:

- classification of `tabular` data with `sklearn`
- regression of `audio` with `pytorch`
- forecasting of `tabular` data with `sklearn`
- anomaly detection of `image` data with `pytorch`
- clustering of `text` with `sklearn`

The other 20 combinations are **only generated and linted**; no test trains them. Run `make setup`, `make check` and
`make pipeline` in such a project before you change it.

Not supported: several data types in one project, object detection, segmentation, reading text in images, speech
recognition, translation, text generation, face or speaker identification, and video.
[Images, text and audio](docs/data-types/index.md) explains the files, the splits, privacy and pretrained models.

## Contribute

See [Contributing](docs/contributing.md) for the setup, the tests and how to add an option.

```bash
uv run pytest -n auto         # fast tests
uv run pytest -m focused -n 2 # tests of single features
uv run pytest -m full -n 2    # train one project for each task
make site               # build the documentation site
```

## Credits and license

The project structure follows
[Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/). This project is not affiliated with it.

This repository has no license file yet. The `license` option applies only to the projects you generate.
