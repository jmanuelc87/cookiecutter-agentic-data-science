| Option | Values | Default | Rules |
| --- | --- | --- | --- |
| [`project_name`](#project_name) | text | `My Data Science Project` | Free text on one line. Must start with a letter, because the package name is derived from it. At most 60 characters. |
| [`description`](#description) | text | `A machine learning project.` | Free text on one line. At most 300 characters. |
| [`author_name`](#author_name) | text | `Your Name` | Free text on one line. At most 100 characters. |
| [`github_owner`](#github_owner) | text | empty | Empty, @user or @org/team. |
| [`python_version`](#python_version) | `3.12`, `3.13`, `3.14` | `3.12` | Exactly one of the values |
| [`data_type`](#data_type) | `tabular`, `image`, `text`, `audio`, `none` | `tabular` | Exactly one of the values |
| [`task`](#task) | `classification`, `regression`, `forecasting`, `anomaly_detection`, `clustering`, `r2r` | `classification` | Exactly one of the values |
| [`input_resource`](#input_resource) | `none`, `text`, `image`, `audio` | `none` | Exactly one of the values |
| [`output_resource`](#output_resource) | `none`, `text`, `image`, `audio` | `none` | Exactly one of the values |
| [`framework`](#framework) | `sklearn`, `pytorch` | `sklearn` | Exactly one of the values |
| [`tracking`](#tracking) | `mlflow`, `wandb` | `mlflow` | Exactly one of the values |
| [`data_versioning`](#data_versioning) | `dvc`, `none` | `dvc` | Exactly one of the values |
| [`docs`](#docs) | `mkdocs`, `none` | `mkdocs` | Exactly one of the values |
| [`license`](#license) | `none`, `MIT`, `Apache-2.0`, `MITNC-1.0` | `none` | Exactly one of the values |
| [`copyright_holder`](#copyright_holder) | text | the value of `author_name` | Free text on one line. If missing, author_name is used. Every license except none needs a real name. At most 200 characters. |
| [`copyright_year`](#copyright_year) | text | the current year | Four digits in quotes, such as "2026". If missing, the current year is used. |
