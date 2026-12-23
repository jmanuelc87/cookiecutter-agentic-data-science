# Pipeline

The pipeline can always be repeated from the raw data. Files in `data/raw` are never changed.

| Command | Reads | Writes |
|---|---|---|
{% if cookiecutter.task == "r2r" %}
| `make data` | manifest{% if cookiecutter.__r2r_pair != "T2T" %} and files{% endif %} | `data/interim/dataset.csv` and `reports/data_report.json` |
| `make features` | validated pairs | `data/processed/train.csv`, `validation.csv` and `test.csv` |
| `make train` | training and validation pairs | `models/model/` and `reports/training.json` |
| `make evaluate` | model and all pairs | `reports/` and `data/processed/evaluation/` |
| `make review` | evaluated outputs | `reports/review/` |
| `make predict` | model and new inputs | `data/generated/<run_id>/` |
{% else %}
{% if cookiecutter.data_type == "tabular" %}
| `make data` | raw data | `data/interim/dataset.csv` |
{% else %}
| `make data` | manifest{% if cookiecutter.data_type == "text" %} and text files, if any{% else %} and files{% endif %} | `data/interim/dataset.csv` and `reports/data_report.json` |
{% endif %}
| `make features` | validated dataset | `data/processed/train.csv` and `test.csv` |
| `make train` | training rows | `models/model/` and `reports/training.json` |
| `make evaluate` | model, training and test rows | `reports/`{% if cookiecutter.task == "anomaly_detection" %} and `data/processed/review.csv`{% endif %} |
| `make predict` | model and {{ "recent history" if cookiecutter.task == "forecasting" else "new rows" }} | `data/processed/predictions.csv` |
{% endif %}

`make pipeline` runs everything from data to evaluate.

{% if cookiecutter.data_versioning == "dvc" %}
DVC runs the steps defined in `dvc.yaml` and skips those whose inputs did not change. A skipped
training step creates no new tracking run; `make pipeline FORCE=1` repeats everything.
{% else %}
Make runs the steps and skips those whose inputs did not change. A skipped training step creates no
new tracking run; `make -B pipeline` repeats everything. The hash of the raw data is stored in
`reports/run.json`.
{% endif %}

## Rules

{% include "tasks/r2r/docs/rules.md" if cookiecutter.task == "r2r" else "tasks/" ~ cookiecutter.task ~ "/rules.md" if cookiecutter.data_type == "tabular" else "data/media/docs/rules.md" %}
