## Model

{% if cookiecutter.framework == "pytorch" %}
Each candidate in `configs/training.yaml` is a small neural network, an autoencoder, that learns to
{% if cookiecutter.data_type == "tabular" %}
reproduce normal rows. The score is its error. Results can differ slightly between CPU, MPS and CUDA.
{% else %}
reproduce normal samples. The score is its error. `baseline_simple`, an Isolation Forest on simple values,
shows whether the network is worth it. Results can differ slightly between CPU, MPS and CUDA.
{% endif %}
{% else %}
{% if cookiecutter.data_type == "tabular" %}
Each candidate in `configs/training.yaml` is an Isolation Forest. The score is high for rows that random
splits separate quickly from the others.
{% else %}
Each candidate in `configs/training.yaml` is an Isolation Forest on reduced TF-IDF values. The score is high
for texts that random splits separate quickly from the others.
{% endif %}
{% endif %}
Labels are used only to compare the candidates and to evaluate them. If you work without labels, keep one
candidate and explain here why its settings suit the data, because nothing can tune them.

## Results

`reports/run.json` holds the metrics of the last run and `reports/error_analysis.json` describes the flagged
rows. `data/processed/review.csv` lists the rows with the highest scores for a person to review. Do not
copy numbers or row IDs into this file.

**Alerts are findings to review, not proven facts.** A high score means that a row is unusual, not that
something is wrong with it.
