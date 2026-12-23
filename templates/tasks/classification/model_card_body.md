## Model

Cross-validation on the training data chooses one of the candidates in `configs/training.yaml` and the
probability threshold.
{% if cookiecutter.framework == "pytorch" %}
Each candidate is a small neural network. It is compared with the class frequencies and a linear model.
Results can differ slightly between CPU, MPS and CUDA.
{% else %}
It is compared with the class frequencies.
{% endif %}

## Results

`reports/run.json` holds the metrics of the last run and `reports/error_analysis.json` the results for each
class and the errors by segment. Do not copy numbers into this file.
