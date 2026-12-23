{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set module = cookiecutter.__module_name %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set media = output != "text" %}
{% set dvc = cookiecutter.data_versioning == "dvc" %}
{% set files = pair != "T2T" %}
- **Split:** pairs with the same input, the same output or the same group always stay together. The code stops if
  one of them is in two parts, or if training data is not older than test data with a time split.
- **Checkpoints:** validation inputs pick the checkpoint, by the quality of the generated outputs. A lower loss does not
  always mean better outputs.
- **Test data:** only `make evaluate` reads it.
- **Baselines:** every result is shown next to the output of the most similar training input{% if input == output %} and to the unchanged
  input{% endif %}.
- **Wrong inputs:** the model also receives the inputs of other pairs. A model that uses its input must then get worse.
- **Copies:** outputs that are almost identical to a training output are listed.
{% if media %}
- **People:** numbers cannot show whether an output is good, so a person reviews outputs without knowing who made
  them.
{% endif %}
