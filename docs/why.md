# Why this template?

## The problem

An AI agent can write a complete machine learning project in minutes. Two things often go wrong:

- **The agent guesses.** It invents a target, a metric or a way to split the data when nobody gave one.
  The code runs, but it answers the wrong question.
- **The result looks better than it is.** Test rows leak into training, or the model is never compared
  with a simple one. This is hard to see in a large amount of new code.

An empty folder makes both problems worse, because the agent must also invent the structure, the commands
and the checks each time.

## What the template does about it

- **It starts from something that runs.** A new project trains and evaluates a model on synthetic data. The
  agent changes a working example instead of starting from nothing.
- **It separates facts from code.** `project_brief.yaml` holds what only a person can know. The agent is told
  to ask for these facts, and a check fails if demo values remain when the brief is marked as ready.
- **It says exactly what is left to do.** `CUSTOMIZE.md` lists each task with its goal, its files, its limits and
  the command that proves it is done.
- **It checks for common mistakes.** Tests look for leakage, use of the test set and missing baselines.
- **It keeps one set of commands.** `make check` and `make pipeline` mean the same in every project.

These rules reduce the risk of a wrong result. They do not remove it: an agent can ignore an instruction, and
no test can tell whether the target is the right one. A person must still review the work.

## Who it is for

- Data scientists who use a coding agent and want to review its work quickly.
- Teams that want the same structure and commands in every project.
- People who work without an agent. Every step can be done by hand.

## When not to use it

The template is for **tables, images, texts or recordings**, and has six [tasks](all-options.md#task):
classification, regression, forecasting of numbers, anomaly detection, clustering, and turning one text, image or sound into
another. Choose something else if you need:

- two data types in one project, except for one [pair of input and output](r2r/index.md)
- to find objects in images, or to chat with a model
- natural speech, realistic photos or fluent text without a pretrained model and a GPU
- to recognize the face or the voice of a person
- several targets for each row, probabilistic forecasts, or anomalies within sequences
- a service that answers predictions online, or a Docker image
- automatic searches over many settings
- Windows, or a Mac with an Intel processor
- a single quick look at some data, for which a notebook is enough

If your data fits in one table with a row for each prediction, a regression can still answer a question about the
future. The [store sales example](examples/store-sales.md) shows this.
