# Example 1: customer churn

## The situation

A fictional subscription service loses customers every month. Its retention team can call some of them, but does
not know whom to call. The company has a table with one row for each customer and month. This is the simplest
start: almost every option keeps its default.

## Ask an agent

Clone the template and open it in your coding agent, as in the [quickstart](../index.md#quickstart). Then paste this:

```{ .text .wrap }
--8<-- "examples/customer-churn/request.md"
```

### If the request is incomplete

A short request also works, but the agent then has to ask. This one leaves out the author and the license:

```{ .text .wrap }
--8<-- "examples/customer-churn/incomplete-request.md"
```

In a test session, an agent replied with the questions below. The reply is shortened, and another agent may use
other words.

> Before I generate the project, which license do you want for it: `none`, `MIT`, `Apache-2.0` or `MITNC-1.0`?
>
> If you pick anything other than `none`, also tell me who holds the copyright.
>
> You didn't specify the other options, so I plan to use these. Tell me if you want any changed:
>
> - Name: "Customer Churn"
> - Author: "Data Science Team", a placeholder. Send me the real person or team name if you have one.
> - Task: classification, because each customer either cancels or doesn't
> - Framework: scikit-learn. Experiment tracking: MLflow. Data versioning: DVC. Documentation site: MkDocs.
>
> Nothing has been generated yet.

The agent must not choose a license for you. For everything else, it can use a default if it tells you.

## The answers

The agent turns the request into this file:

```json
--8<-- "examples/customer-churn/answers.json"
```

| Not a default | Reason |
|---|---|
| `project_name`, `description`, `author_name` | given in the request |
| `license`: `MIT` | the request names it |
| `copyright_holder` | the MIT license needs a real name, and the company is not the author |

`task` keeps its default, `classification`, because the answer is yes or no. `copyright_year` is left out, so the
template uses the current year.

## Run it

The agent runs these commands in the template folder. You can also run them yourself:

```console
--8<-- "generated/output/customer-churn.txt"
```

The path depends on where you cloned the template.

## What you get

`dvc.yaml` and `.dvc/` are there because of DVC, `mkdocs.yml` and `docs/` because of MkDocs, and `LICENSE` because of
the MIT license.

```text
--8<-- "generated/trees/customer-churn.txt"
```

## The project brief

The new project contains a brief with demo values. After the person has answered the agent's questions, it could
look like this. The comments show who gave each fact:

```yaml
--8<-- "examples/customer-churn/project_brief.yaml"
```

The numbers are decisions of the fictional team, not results.

## What happens next

**The agent starts with:**

1. `data-schema`: describe the columns in `dataset.py` and create similar synthetic data.
2. `data-loading`: load the real file, and delete the `demo_data` step in `dvc.yaml`.
3. `features`: for example, the change in use since last month. Age and postal code stay out, as the brief says.

**Run after each task**, and at the end:

```bash
make check
make pipeline
make docs
```

**A person decides:**

- what counts as "cancelled", for example whether a pause does
- whether the retention team may use the scores, after reading `reports/run.json` and the error analysis
- whether to run `make promote`

[Using the template](../using-the-template.md) explains each step.
