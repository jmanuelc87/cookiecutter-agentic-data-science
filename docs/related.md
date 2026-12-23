# Related projects

## Cookiecutter Data Science

[Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) by DrivenData is the model for the
folder structure of the projects and for the pages of this site. This project is not affiliated with it, copies no
files from it and does not need its `ccds` package.

The main differences:

| | Cookiecutter Data Science | This template |
|---|---|---|
| Tools | you choose the environment manager, linter and more | one fixed set: uv, Ruff, mypy, pytest |
| Example code | optional starting files | a complete pipeline that runs on synthetic data |
| Kinds of project | data science in general | classification, regression, forecasting, anomaly detection and clustering |

Choose Cookiecutter Data Science if you want a flexible structure and will write the code yourself.

## Cookiecutter

[Cookiecutter](https://cookiecutter.readthedocs.io/) turns this template into a project.

## Tools in the generated projects

| Tool | Used for | Included |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | Python versions and dependencies | always |
| [Ruff](https://docs.astral.sh/ruff/) | code style | always |
| [mypy](https://mypy.readthedocs.io/) | type checks | always |
| [pytest](https://docs.pytest.org/) | tests | always |
| [pandas](https://pandas.pydata.org/) | tables | always |
| [scikit-learn](https://scikit-learn.org/) | preprocessing, metrics and simple models | always |
| [PyTorch](https://pytorch.org/) | neural networks | [`framework`](all-options.md#framework) is `pytorch` |
| [MLflow](https://mlflow.org/) | local experiment tracking | [`tracking`](all-options.md#tracking) is `mlflow` |
| [Weights & Biases](https://wandb.ai/site/) | experiment tracking, offline at first | [`tracking`](all-options.md#tracking) is `wandb` |
| [DVC](https://dvc.org/) | data versions and pipeline steps | [`data_versioning`](all-options.md#data_versioning) is `dvc` |
| [MkDocs](https://www.mkdocs.org/) | documentation of the project | [`docs`](all-options.md#docs) is `mkdocs` |

## This site

This site is built with [Zensical](https://zensical.org/).
