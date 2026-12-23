- **Split:** rows are split at random, by group or by time, as set in `project_brief.yaml`. The code stops
  if a row or group is in both parts, or if training data is not older than test data.
- **Features:** only the columns listed in the brief. IDs are rejected.
- **Number of groups:** cross-validation on the training data picks it within the range in the brief. The
  test data only shows whether the groups also describe unseen rows.
- **Fitting:** scaling and other preprocessing are fitted on training rows only.
- **Baseline:** the same model on data in which every column is shuffled separately. If the model is not
  clearly better, the results say that there is little evidence of groups.
- **Stability:** the groups are formed again from resampled rows and compared.
- **Group numbers:** group 1 is the largest. Numbers are not comparable between model versions.
