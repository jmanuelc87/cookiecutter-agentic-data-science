# Pipeline

The pipeline can always be repeated from the raw data. Files in `data/raw` are never changed.

| Command | Reads | Writes |
|---|---|---|
| `make data` | raw data | `data/interim/dataset.csv` |
| `make features` | validated dataset | `data/processed/train.csv` and `test.csv` |
| `make train` | training rows | `models/model/` and `reports/training.json` |
| `make evaluate` | model, training and test rows | `reports/` |
| `make predict` | model and new rows | `data/processed/predictions.csv` |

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

- **Split:** `project_brief.yaml` sets the strategy: random, by group, or by time. The code stops if
  a row ID or group is in both parts, or if training data is not older than evaluation data.
- **Fitting:** preprocessing is fitted on training rows only, also inside each cross-validation fold.
- **Model choice:** cross-validation on the training data picks the model. Only the evaluate step
  reads the test data.
{% if cookiecutter.framework == "pytorch" %}
- **Early stopping:** the network uses training rows held out with the same split strategy.
- **Baselines:** every result is shown next to a dummy model and a linear model.
{% else %}
- **Baseline:** every result is shown next to a dummy model.
{% endif %}
- **Prediction:** new rows go through the same saved preprocessing and model.
