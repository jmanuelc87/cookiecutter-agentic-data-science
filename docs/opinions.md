# Opinions

The template makes some decisions for you. This page lists them with the reason for each, so you can decide
whether you agree.

## Raw data never changes

Files in `data/raw` are only read. Cleaning happens in code and writes to `data/interim` and
`data/processed`.

**Why:** if raw data changes, nobody can repeat an old result or find out where a wrong value came from.

Data is also never committed to Git. With DVC, Git stores a small pointer file and DVC stores the data.

## The pipeline is defined once

The steps from raw data to evaluation are written in one place: `dvc.yaml` with DVC, or the `Makefile` without
it. The commands stay the same.

**Why:** with two definitions, one is soon out of date, and it is not clear which one produced a result.

## Notebooks are for exploration

Notebooks may explore data and explain results. Code that is used twice moves into the package.

**Why:** cells can run in any order, so a notebook is hard to repeat, test and review.

## The agent fills gaps, but does not choose the target or metric

`project_brief.yaml` contains the target, the metric, the smallest acceptable score, the split strategy and what
may leave the machine. The agent must ask for these facts. It then writes the code: loading, features, models,
plots and documentation.

**Why:** a model is only useful if it answers the question that somebody has. The data does not say which
question that is, but an agent can always find a target that is easy to predict.

## The test set is protected

Cross-validation on the training data chooses the model; for images, text and audio, one validation split is enough. Only `make evaluate` reads the test set. The split
follows the brief: at random, by group or by time. The code stops if a row or a group is in both parts, or if
training data is not older than test data.

**Why:** a test set that helps to choose the model no longer shows how the model does on new data.

The files that define the split, the metrics and these tests are marked as protected. With the
[`github_owner`](all-options.md#github_owner) option and branch protection on GitHub, only the code owner can
approve changes to them. Without both, the protection is an instruction, not a lock.

## Preprocessing learns from training rows only

Averages, scales and categories are learned inside each training fold, and saved together with the model.
Prediction uses the same saved steps.

**Why:** learning them from all rows leaks information about the test set. Two versions of the same code for
training and prediction soon differ.

## Every model is compared with a baseline

Each evaluation also scores simple baselines that suit the [task](all-options.md#task), such as a model that
ignores the features or repeats the last value. They appear in `reports/run.json`.

**Why:** a score has no meaning alone. If 95% of the customers stay, a model that always says "stays" is 95%
accurate and useless.

## People approve promotion

Training registers a model as `candidate`. Only `make promote` makes it the `champion`. The command shows the
results and then asks a person to type a word. It refuses to run without an interactive terminal.

**Why:** using a model affects people. Somebody must be responsible for that decision.

## Nothing leaves the machine by default

Tracking is local or offline. The brief says whether data, results or cloud GPUs are allowed. The tracking code
refuses to send runs to another machine if the brief does not allow it.

**Why:** a tool that uploads by default is easy to forget. Permission should be a decision, not an accident.

## Results are generated, not typed

Reports and documentation refer to `reports/run.json` instead of repeating its numbers.

**Why:** a number that was typed by hand is wrong after the next run.

## One toolset

Every project uses uv, Ruff, mypy, pytest and Make. These are not options.

**Why:** instructions can name one exact command instead of several, and people can move between projects
without learning new ones.

## Change what does not fit

The new project is yours, and it does not depend on the template. If one of these rules does not suit your case,
change it on purpose, and write down why.
