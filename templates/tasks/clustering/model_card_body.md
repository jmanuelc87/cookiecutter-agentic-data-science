## Model

{% if cookiecutter.data_type == "tabular" %}
K-means on scaled features. Cross-validation on the training data chooses the number of groups within the
range in `project_brief.yaml`. Rows belong to the nearest group center.
{% else %}
K-means on {{ "reduced TF-IDF values" if cookiecutter.framework == "sklearn" else "the values that a small neural network calculates for each sample" }}. A validation
split of the training data chooses the number of groups within the range in `project_brief.yaml`. Samples
belong to the nearest group center.
{% endif %}

## Results

`reports/run.json` holds the metrics of the last run and `reports/group_profiles.md` describes each group. Do
not copy numbers into this file.

**Groups are findings to review, not proven facts.** The model always returns groups, also when the data
has none. Read `evidence_of_groups` in `reports/run.json` first. The two-dimensional figure is only for
viewing.

## Names of the groups

<!-- AGENT:EXTEND group-names -->

The groups have no names yet. A person must approve every name, because a name suggests more than the data
shows. Names belong to one model version: group numbers can change when the model is trained again.
