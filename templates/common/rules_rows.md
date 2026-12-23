- **Split:** rows are split at random, by group or by time, as set in `project_brief.yaml`. The code stops
  if a row or group is in both parts, or if training data is not older than test data.
{% if cookiecutter.task == "classification" %}
  Random splits keep the share of each class. The code stops if a class has too few rows.
{% endif %}
- **Fitting:** preprocessing is fitted on training rows only, also inside each cross-validation fold.
- **Model choice:** cross-validation on the training data picks the model. Only `make evaluate` reads the
  test data.
{% if cookiecutter.framework == "pytorch" %}
- **Early stopping:** the network uses training rows held out with the same split strategy.
{% endif %}
{% if cookiecutter.task == "classification" %}
- **Threshold:** for two classes, cross-validation on the training data picks the probability above which a
  row counts as positive, using the costs in the brief. It is saved with the model.
- **Baselines:** every result is shown next to the class frequencies of the training data{% if cookiecutter.framework == "pytorch" %} and a linear
  model{% endif %}.
{% else %}
- **Baselines:** every result is shown next to the median of the training data{% if cookiecutter.framework == "pytorch" %} and a linear model{% endif %}.
{% endif %}
- **Prediction:** `make predict` uses the same saved preprocessing and model.
