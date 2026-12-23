# Using the template

This page follows the order of work, from a [generated project](index.md#quickstart) to a finished model. Each
step says who does it:

| Step | Person | Agent |
|---|---|---|
| [Check the new project](#check-the-new-project) | reads the options | can run the commands |
| [Set up version control](#set-up-version-control) | creates the repository | can commit if you ask |
| [Install the environment](#install-the-environment) | | runs it |
| [Complete the project brief](#complete-the-project-brief) | **gives the facts** | asks, and writes them down |
| [Add your data](#add-your-data) | **provides the files** | writes the code that loads them |
| [Let the agent complete the tasks](#let-the-agent-complete-the-tasks) | reviews each change | does the work |
| [Run the pipeline](#run-the-pipeline) | | runs it |
| [Review the results](#review-the-results) | **decides what they mean** | reports them |
| [Promote a model](#promote-a-model) | **only a person** | must not do this |

Without an agent, you do both columns yourself. The commands are the same.

## Check the new project

Open the project folder and look at `.template-answers.json`, which records the options. If one is wrong, delete the
folder and generate the project again. This is easier now than later.

`make` lists all commands:

```console
--8<-- "generated/output/customer-churn-make.txt"
```

## Set up version control

```bash
git init
git add --all
git commit -m "chore: create project from template"
```

Then create an empty repository on GitHub, or elsewhere, and push to it. The project has a GitHub workflow that runs
`make check` on every pull request.

If you set [`github_owner`](all-options.md#github_owner), also turn on branch protection for `main` with **Require
review from Code Owners**. Without it, the protected files are not locked.

## Install the environment

```bash
make setup
make check
make pipeline
```

These commands run on synthetic data. If one fails, fix that first, because your own code is not the cause.
`make setup` creates `uv.lock`. Commit it, so that everybody uses the same versions.

On a Lightning.ai machine with a GPU, use the [GPU commands](#gpus-on-lightningai) instead of `make setup`.

## Complete the project brief

**A person must give these facts.** `project_brief.yaml` asks for facts that depend on the
[task](all-options.md#task). For classification and regression, they are:

- the problem, and the decision that the model supports
- the target column, with the cost of errors or the unit and range of the target
- the columns that identify a row
- the moment of prediction, and the columns that are not yet known then
- the metric and the smallest acceptable score
- the split: at random, by group or by time
- for images, text and audio: whether people are involved, the permission to use the data, and its languages or
  recording conditions
- how sensitive the data is, and what may leave the machine

Open the project in your coding agent and ask:

```{ .text .wrap }
Read AGENTS.md. Then ask me for the missing facts in project_brief.yaml, one group at a time.
Do not guess any of them.
```

When all facts are there, set `status: ready`. From then on, `make check` fails if a demo value is left in the brief.
It also fails until the code knows your columns, which is the first task of the agent.

Every [example](examples/index.md) has a completed brief.

## Add your data

Put the original files in `data/raw`, and do not change them again. Git ignores them. For images, text and audio, see
[Your files](data-types/index.md#your-files).

With DVC, record their version:

```bash
uv run --no-sync dvc add data/raw/<file>
```

Then the agent sets `raw_path` and `scoring_path` in `configs/training.yaml` and, with DVC, deletes the `demo_data`
step in `dvc.yaml`.

!!! warning "Sensitive data"

    The project's `AGENTS.md` tells the agent not to read or print sensitive raw data. This is an instruction, not a
    lock. If the agent must not see the data, do not give it access to the machine that has it. Give it a description
    of the columns instead.

## Let the agent complete the tasks

`CUSTOMIZE.md` lists the tasks in order, such as the schema, the features, the model and the error analysis. Each
one has a goal, the files, the constraints and a command that shows that it is done. The places in the code are
marked with `AGENT:EXTEND`.

```{ .text .wrap }
Complete the first task in CUSTOMIZE.md, then run make check. Show me the result before you start the next task.
```

**The person reviews each change.** Look for three things:

- Does the change use only information that is known at the moment of prediction?
- Did a protected file change? These are the split, the metrics, the guardrail tests and the brief.
- Was a test removed or made weaker?

## Run the pipeline

```bash
make pipeline
```

This checks the data, builds the features, chooses a model within the training data, and scores it and the baselines on
the test set. Run one part with `make data`, `make features`, `make train` or `make evaluate`. Steps whose inputs did
not change are skipped.

Then, if the project has a documentation site, run `make docs`.

## Review the results

| File | Content |
|---|---|
| `reports/run.json` | scores, baselines, settings, a fingerprint of the data and the Git commit |
| `reports/error_analysis.json` | the results for each segment of the data |
| `reports/figures/` | figures |
| `reports/model-card.md` | intended use, limits and risks |

**The person decides whether the model is good enough.** Ask:

- Is it clearly better than the baselines, and not only better?
- Does it reach the smallest acceptable score in the brief?
- Are the errors much worse for some group of people or cases?
- Is the score too good? This is often leakage.

Do not repeat this until the test score is good. Each look at the test set makes it less trustworthy.

## Promote a model

**Only a person may do this.**

```bash
make promote
```

The command shows the model, its score and whether it beats the baselines. Then it asks you to type `champion`. It
does not stop you if the score is too low, so read it first. It refuses to run without an interactive terminal.

To score new rows with the trained model, run `make predict`. It reads the file in `scoring_path` and writes
`data/processed/predictions.csv`.

## GPUs on Lightning.ai

This needs a project with `framework` set to `pytorch`. In a Lightning.ai Studio with a GPU:

```bash
make setup-gpu
make gpu-check
make pipeline
```

- `make setup-gpu` installs PyTorch for CUDA instead of the CPU version.
- `make gpu-check` runs one training step on the GPU, and fails if there is none.
- Always use the Make commands. A plain `uv run` or `uv sync` can replace the GPU version of PyTorch.
- Copy data to the machine only if `cloud_gpu_allowed` is `true` in the brief.
- **A person starts and stops the machine**, or approves it, because it costs money.

On a Mac, `make setup` is enough. PyTorch then uses the graphics chip of the Mac.

## DVC

With DVC, `dvc.yaml` defines the pipeline.

- Commit `dvc.yaml`, `dvc.lock` and the `*.dvc` files to Git. They contain no data.
- `make pipeline FORCE=1` runs all steps again, even if nothing changed.
- To share the data, add a remote storage. The project's README shows the commands. **A person must approve this**,
  because data then leaves the machine.

Without DVC, Make runs the same steps. You must then keep old versions of the data yourself.

## MLflow or W&B

=== "MLflow"

    Runs are stored in `.tracking/` on your machine. To look at them:

    ```bash
    uv run --no-sync mlflow ui --backend-store-uri sqlite:///.tracking/mlflow.db
    ```

    To use a server, set `MLFLOW_TRACKING_URI` in `.env`. The code refuses a server on another machine until
    `run_data_allowed` is `true` in the brief.

=== "W&B"

    Weights & Biases starts offline and stores runs in `.tracking/`. No account is needed. To share runs, **a person
    decides** to:

    1. Set `run_data_allowed` to `true` in the brief.
    2. Log in with `uv run --no-sync wandb login`.
    3. Upload the earlier runs with `uv run --no-sync wandb sync .tracking/wandb/offline-run-*`.
    4. Set `WANDB_MODE=online` in `.env` for new runs.

    `make promote` needs online mode, because it uses the W&B registry.

## Common errors

| Message | What to do |
|---|---|
| `unknown option. Did you mean …?` | Correct the name in `answers.json`. |
| `already exists; nothing was changed` | A folder with this name exists. Choose another name or another `--output-dir`. |
| `status is ready but demo values remain in …` | Replace the listed values in `project_brief.yaml`. |
| `columns named in project_brief.yaml but not in SCHEMA` | Describe your columns in `dataset.py`, the first task in `CUSTOMIZE.md`. |
| `still points to the synthetic demo data` | Set `raw_path` in `configs/training.yaml` to your file. |
| `row IDs appear in both training and evaluation data` | The ID columns do not identify a single row. Correct `id_columns`, or remove duplicates. |
| `training data is not strictly older than evaluation data` | Check the split column. The code does not allow future rows in the training data. |
| `… reports/data_report.json has their IDs` | Look at the listed samples, then correct the manifest. |
| `… is not on this machine. Ask a person to run make fetch-model` | Download the pretrained model that `configs/training.yaml` names. |
| `CUDA is not available` | Use a machine with an NVIDIA GPU, and run `make setup-gpu`. |
| `WANDB_MODE is offline` | Promotion needs W&B online mode. See [MLflow or W&B](#mlflow-or-wb). |
| `promotion needs a person to confirm it` | Run `make promote` yourself in a terminal. |

If an answer is rejected, [All options](all-options.md) has the rules for each value.
