- **Split:** always by time, with the same cutoffs for every series. The test data is the final period, at
  least one horizon long. The code stops if training data has values from after the first test origin.
- **Backtesting:** the forecast origin moves through the training data to pick the model. Only
  `make evaluate` reads the test data.
- **Features:** only values that are known at the forecast origin. Later values are used only for the
  columns in `known_in_advance`.
- **Direct forecasts:** every step is predicted from the origin. No forecast is used as an input.
- **Fitting:** preprocessing and the scale of the MASE metric come from training periods only.
{% if cookiecutter.framework == "pytorch" %}
- **Early stopping:** the network uses the latest forecasts of the training data, without overlap.
{% endif %}
- **Baselines:** every result is shown next to the last known value and, if there is a seasonal period, the
  value one season earlier.
- **Gaps:** missing or repeated periods and series that are too short stop the pipeline. Nothing is filled
  in silently.
