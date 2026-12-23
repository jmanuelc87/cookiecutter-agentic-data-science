# Agentic Data Science Template

A [Cookiecutter](https://cookiecutter.readthedocs.io/) template that creates machine learning projects for AI agents and
people: classification, regression, forecasting, anomaly detection and clustering, for tables, images, text or audio, and
models that turn one text, image or sound into another. A new project already trains, evaluates and documents a small model on synthetic data. It contains written instructions for the agent, or person, who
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

[Images, text and audio](docs/data-types/index.md) explains the files, the splits, privacy and pretrained models.

## Resource to resource

With `"task": "r2r"`, a project learns to turn one resource into another from paired examples: one pair, in one direction.
`input_resource` and `output_resource` choose it.

| Pair | Example | Pretrained model | Tested by |
|---|---|---|---|
| **T2T** text to text | translate a sentence | language model with LoRA | network and tiny pretrained model |
| **T2I** text to image | draw what a text describes | diffusion model with LoRA | **training from scratch**, tiny pretrained model |
| **T2A** text to audio | play the sound that a text names | not supported | network |
| **I2T** image to text | write a caption | image-and-text model with LoRA | network and tiny pretrained model |
| **I2I** image to image | remove noise from a scan | not supported | network |
| **I2A** image to audio | make a sound that fits a picture | not supported | **training from scratch** |
| **A2T** audio to text | transcribe a recording | speech recognition model, full or LoRA | **training from scratch**, tiny pretrained model |
| **A2I** audio to image | draw what a sound stands for | not supported | network |
| **A2A** audio to audio | remove noise from a recording | not supported | network |

"Network" means that a test builds the untrained model, calculates its loss and generates one output.

**Models trained from scratch are for testing the pipeline and for small, simple domains.** They won't produce natural speech,
realistic photos or fluent text. Useful results usually need a pretrained model and a GPU. No test uses a real pretrained
model or a GPU. [Resource to resource](docs/r2r/index.md) explains the data, the checks, the human review and consent.

## Not supported

Several data types in one project (except for one `r2r` pair), object detection, segmentation, reading text in images, chat,
face or speaker identification, video, and long audio or documents.

## Contribute

See [Contributing](docs/contributing.md) for the setup, the tests and how to add an option.

```bash
uv run scripts/run_tests.py --suite fast      # generate all 34 projects
uv run scripts/run_tests.py --suite focused   # tests of single features
uv run scripts/run_tests.py --suite full --project r2r-pytorch-text-image   # train one of eight projects
make site                                     # build the documentation site
```

## Credits and license

The project structure follows
[Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/). This project is not affiliated with it.

This repository has no license file yet. The `license` option applies only to the projects you generate.
