{% set task = cookiecutter.task %}
{% set network = cookiecutter.framework == "pytorch" %}
- **Split:** samples are split at random, by group or by time, as set in `project_brief.yaml`. The code stops
  if a sample, a group or identical content is in both parts, or if training data is not older than test
  data. It warns about near-duplicates in both parts.
- **Independence:** the brief names a group column, such as a patient, speaker, author or device, or the
  person who confirmed that the samples are independent.
- **Parts:** original files are split first, so all parts of one file stay on the same side.
{% if task == "clustering" %}
- **Number of groups:** a validation split of the training data picks it within the range in the brief. The
  test data only shows whether the groups also describe unseen samples.
{% else %}
- **Model choice:** a validation split of the training data picks the model. Set `model_selection` to
  `cross_validation` in `configs/evaluation.yaml` for small datasets. Only `make evaluate` reads the test
  data.
{% endif %}
- **Fitting:** {{ {"image": "averages for scaling", "text": "vocabularies and word weights", "audio": "averages for scaling"}[cookiecutter.data_type] }}{% if task in ["anomaly_detection", "clustering"] and not network %} and the reduction to fewer dimensions{% endif %} come from training samples only.
{% if network %}
- **Augmentation:** only training samples are changed at random, never validation or test samples.
- **Early stopping:** the network uses training samples held out with the same split strategy.
{% endif %}
{% if task == "classification" %}
- **Threshold:** for two classes, validation samples pick the probability above which a sample counts as
  positive, using the costs in the brief. It is saved with the model.
{% elif task == "anomaly_detection" %}
- **Labels:** they never take part in fitting and are never features. With labels, the validation split
  compares the candidates. Without labels, the settings are fixed and not tuned.
- **Direction:** a higher score always means more unusual, whatever the detector returns.
- **Threshold:** the scores of held-out training samples and the alert budget set it, because a detector
  scores samples that it has already seen as too normal. It is saved with the model.
{% endif %}
{% if task == "classification" %}
- **Baselines:** every result is shown next to the class frequencies of the training data{% if network %} and to
  `baseline_simple`{% endif %}.
{% elif task == "regression" %}
- **Baselines:** every result is shown next to the median of the training data{% if network %} and to
  `baseline_simple`{% endif %}.
{% elif task == "anomaly_detection" %}
- **Baselines:** every result is shown next to a robust z-score{% if network %}, `baseline_simple`{% endif %} and, with labels, random
  scoring, whose average precision is the share of known anomalies.
- **Without labels:** only the alert rate and the stability of the scores are reported. Nothing shows which
  alerts are right until a person reviews them.
{% else %}
- **Baseline:** the same model on data in which every column is shuffled separately. If the model is not
  clearly better, the results say that there is little evidence of groups.{% if network %} `baseline_simple` groups simple
  values instead; its silhouette score belongs to other values, so it is shown but not compared.{% endif %}

- **Stability:** the groups are formed again from resampled samples and compared.
- **Group numbers:** group 1 is the largest. Numbers are not comparable between model versions.
{% endif %}
{% if network %}
- **Simple baseline:** `baseline_simple` is a scikit-learn model on {{ {"image": "8 x 8 gray pixels", "text": "TF-IDF values", "audio": "the average energy of each mel band"}[cookiecutter.data_type] }}. If the network is
  not clearly better, use the simple model.
{% endif %}
