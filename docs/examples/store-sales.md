# Example 2: store sales

## The situation

A fictional chain of stores plans its deliveries once a week. Some stores receive too much, others too little. The
company wants to predict the sales of each store for the coming week, and to try a neural network on a rented GPU.

!!! note "This is a regression, not a forecasting model"

    The template does not support time series forecasting. This case works because the table already has one row for
    each store and week, with the sales of earlier weeks as columns. The model predicts one number for each row. If
    your data does not look like this, use a forecasting library instead.

## Ask an agent

Clone the template and open it in your coding agent, as in the [quickstart](../index.md#quickstart). Then paste this:

```{ .text .wrap }
--8<-- "examples/store-sales/request.md"
```

## The answers

The agent turns the request into this file:

```json
--8<-- "examples/store-sales/answers.json"
```

| Not a default | Reason |
|---|---|
| `project_name`, `description`, `author_name` | given in the request |
| `task`: `regression` | sales are a number |
| `framework`: `pytorch` | the request asks for a neural network; `sklearn` is the better first choice for most tables |
| `tracking`: `wandb` | the request asks for Weights & Biases |
| `license`: `Apache-2.0` | the request names it |
| `copyright_holder` | the license needs a real name, and the company is not the author |

## Run it

The agent runs these commands in the template folder. You can also run them yourself:

```console
--8<-- "generated/output/store-sales.txt"
```

The path depends on where you cloned the template.

## What you get

`modeling/network.py` and `tests/test_network.py` are there because of PyTorch. `tracking.py` uses W&B instead of MLflow.
`LICENSE` contains the Apache License 2.0.

```text
--8<-- "generated/trees/store-sales.txt"
```

## The project brief

A completed brief for this case. The comments show who gave each fact:

```yaml
--8<-- "examples/store-sales/project_brief.yaml"
```

The split is by time: the model trains on older weeks and is tested on newer ones. A random split would let it learn
from the future. The numbers are decisions of the fictional team, not results.

## What happens next

### On your own machine

PyTorch runs on the CPU, or on the graphics chip of a Mac. Start here, because it costs nothing:

```bash
make setup
make check
make pipeline
```

### On a GPU machine

A person starts a Lightning.ai Studio with a GPU, and copies the project there. The brief allows this with
`cloud_gpu_allowed: true`. In the Studio:

```bash
make setup-gpu
make gpu-check
make pipeline
```

`make setup-gpu` replaces `make setup` and installs PyTorch for CUDA. `make gpu-check` stops with an error if it finds no
GPU, so you do not pay for a slow run by mistake. Stop the Studio when the training ends.

The project lists both commands:

```console
--8<-- "generated/output/store-sales-make.txt"
```

### Experiment tracking without an account

W&B works in offline mode from the start. Runs and models stay in `.tracking/` in the project. The brief says
`run_data_allowed: false`, so the code refuses online mode even if somebody sets `WANDB_MODE=online`.

To share runs later, a person must change the brief, log in and upload the runs.
[MLflow or W&B](../using-the-template.md#mlflow-or-wb) shows the commands.

### The first tasks for the agent

1. `data-schema`: describe the columns, and create synthetic weeks for a few stores.
2. `features`: for example, the change between the last two weeks, from columns of the same row.
3. `network-architecture`: adjust the size of the network, compared with cross-validation only.

### Decisions for a person

- whether the network is worth it: every evaluation also shows a dummy model and a linear model
- when to start and stop the GPU machine
- whether runs may be uploaded to W&B, which `make promote` needs in this project
