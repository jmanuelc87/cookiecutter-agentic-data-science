## Model

{% if cookiecutter.data_type == "tabular" %}
Cross-validation on the training data chooses one of the candidates in `configs/training.yaml` and the
probability threshold.
{% else %}
A validation split of the training data chooses one of the candidates in `configs/training.yaml` and the
probability threshold.
{% endif %}
{% if cookiecutter.framework == "pytorch" %}
{% if cookiecutter.data_type == "tabular" %}
Each candidate is a small neural network. It is compared with the class frequencies and a linear model.
{% else %}
Each candidate is a small neural network. It is compared with the class frequencies and with
`baseline_simple`, a linear model on simple values.
{% endif %}
Results can differ slightly between CPU, MPS and CUDA.
{% else %}
{% if cookiecutter.data_type == "tabular" %}
It is compared with the class frequencies.
{% else %}
It is a linear model on TF-IDF values, compared with the class frequencies.
{% endif %}
{% endif %}

## Results

`reports/run.json` holds the metrics of the last run and `reports/error_analysis.json` the results for each
class and the errors by segment. Do not copy numbers into this file.
