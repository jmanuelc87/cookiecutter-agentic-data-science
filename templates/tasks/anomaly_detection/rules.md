- **Split:** rows are split at random, by group or by time, as set in `project_brief.yaml`. The code stops
  if a row or group is in both parts, or if training data is not older than test data.
- **Labels:** they never take part in fitting and are never features. With labels, cross-validation on the
  training data compares the candidates. Without labels, the settings are fixed and not tuned.
- **Direction:** a higher score always means more unusual, whatever the detector returns.
- **Threshold:** the training scores and the alert budget set it. It is saved with the model.
- **Fitting:** preprocessing is fitted on training rows only, also inside each cross-validation fold.
{% if cookiecutter.framework == "pytorch" %}
- **Early stopping:** the network uses training rows held out with the same split strategy.
{% endif %}
- **Baselines:** every result is shown next to a robust z-score and, with labels, random scoring, whose
  average precision is the share of known anomalies.
- **Without labels:** only the alert rate and the stability of the scores are reported. Nothing shows which
  alerts are right until a person reviews them.
