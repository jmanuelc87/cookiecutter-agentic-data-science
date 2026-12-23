## Model

Cross-validation on the training data chooses one of the candidates in `configs/training.yaml`.
{% if cookiecutter.framework == "pytorch" %}
Each candidate is a small neural network. It is compared with the training median and a linear model.
Results can differ slightly between CPU, MPS and CUDA.
{% else %}
It is compared with the training median.
{% endif %}

## Results

`reports/run.json` holds the metrics of the last run and `reports/error_analysis.json` the errors by segment
and by target range. Do not copy numbers into this file.
