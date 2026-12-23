{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set module = cookiecutter.__module_name %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set media = output != "text" %}
{% set dvc = cookiecutter.data_versioning == "dvc" %}
{% set files = pair != "T2T" %}
# Model card

<!-- AGENT:EXTEND model-card -->

This describes the demo model, which was trained on synthetic data. **Do not use it for anything real.**

## Intended use

- **Turns** {{ {"text": "a text", "image": "an image", "audio": "a sound"}[input] }} **into** {{ {"text": "a text", "image": "an image", "audio": "a sound"}[output] }} ({{ pair }}).
- **Purpose:** see `purpose` and `output_use` in `project_brief.yaml`.
- **Disclosure:** people who see an output must know that it is generated; see `disclosure` in the brief.
- **Not for:** anything outside this demo, imitating a person without documented consent, or hiding that an output is
  generated.

## Training data and rights

Seeded synthetic pairs, described in the data dictionary. They contain no real people.

- **Inputs and outputs:** `inputs` and `outputs` in the brief state source, license and permission separately.
- **People:** `people` in the brief states whether voices, faces or writing of real people appear, and where their
  consent is documented.
- **Generated data:** none was used for training.

## Evaluation

- **Results:** `reports/run.json` has the score, the baselines, the wrong-input check and the copying check for a fixed sample
  of the test inputs.
- **Human review:** {% if media %}no person has reviewed the demo model. Numbers alone do not show whether outputs are good.{% else %}no person has reviewed the demo model.{% endif %}

- **Primary metric:** `concept_accuracy` only exists in the demo. It says nothing about real data.

## License and data terms

- **Project license:** {{ cookiecutter.__license_name }}
- **Copyright:** {{ cookiecutter.__copyright }}
- **Data terms:** the synthetic demo data has no third-party terms. The data dictionary lists the source and terms of
  inputs and outputs.
- **Pretrained model:** none; the network was trained from scratch.{% if pretrained %} If this changes, write the model ID, the full
  commit hash and the license here.{% endif %}


## Known limits and risks

- Synthetic data says nothing about real performance.
- A model trained from scratch won't produce {{ {"text": "fluent text", "image": "realistic photos", "audio": "natural speech"}[output] }}.
- Inputs that differ from the training data can give outputs that look right but are wrong.
{% if output == "text" %}
- A text can sound certain and still name things that are not in the input.
{% elif output == "audio" %}
- The phase of a sound is estimated, so it sounds artificial.
{% endif %}
- Outputs can repeat training data; see `checks.copying` in `reports/run.json`.
- Name here the groups or situations in which the model is weak or could cause harm.
