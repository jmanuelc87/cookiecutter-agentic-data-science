## Model

Rolling-origin backtesting on the training data chooses one of the candidates in `configs/training.yaml`.
{% if cookiecutter.framework == "pytorch" %}
Each candidate is a small neural network that predicts the whole horizon at once from a window of past
values. Results can differ slightly between CPU, MPS and CUDA.
{% else %}
Each candidate is a gradient boosting model that predicts every step directly from past values and the
calendar.
{% endif %}
It is compared with repeating the last value and the value one season earlier.

## Results

`reports/run.json` holds the metrics of the last run and `reports/error_analysis.json` the errors by step
and by series. Do not copy numbers into this file.
