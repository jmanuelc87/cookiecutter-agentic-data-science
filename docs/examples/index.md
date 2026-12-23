# Examples

Each example goes from a request in plain language to a project that runs, and ends with the decisions that need a
person. The companies are fictional.

| | [1. Customer churn](customer-churn.md) | [2. Store sales](store-sales.md) | [3. Customer segments](customer-segments.md) | [4. Support messages](support-messages.md) | [5. Part defects](part-defects.md) |
|---|---|---|---|---|---|
| Shows | the simplest start | a neural network and a GPU | the smallest project | text in two languages | photos |
| Predicts | whether a customer cancels | the sales of a store next week | the segment of a customer | whether a message is urgent | which photos look unusual |
| [`data_type`](../all-options.md#data_type) | `tabular` | `tabular` | `tabular` | `text` | `image` |
| [`task`](../all-options.md#task) | `classification` | `regression` | `classification` | `classification` | `anomaly_detection` |
| [`framework`](../all-options.md#framework) | `sklearn` | `pytorch` | `sklearn` | `sklearn` | `pytorch` |
| [`tracking`](../all-options.md#tracking) | `mlflow` | `wandb` | `mlflow` | `mlflow` | `mlflow` |
| [`data_versioning`](../all-options.md#data_versioning) | `dvc` | `dvc` | `none` | `dvc` | `dvc` |
| [`docs`](../all-options.md#docs) | `mkdocs` | `mkdocs` | `none` | `mkdocs` | `none` |
| [`license`](../all-options.md#license) | `MIT` | `Apache-2.0` | `none` | `none` | `none` |

If you are new here, start with the first one.

The requests, answers and briefs are files in the
[`examples` folder](https://github.com/jmanuelc87/cookiecutter-agentic-data-science/tree/main/examples) of the
repository. The directory trees and the command output come from projects that were really generated.

A new project trains on synthetic data, so its first scores say nothing about your own data. These pages therefore show
no scores.
