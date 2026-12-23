{% set input, output = cookiecutter.input_resource, cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set module = cookiecutter.__module_name %}
{% set pretrained = pair in ["T2T", "I2T", "A2T", "T2I"] %}
{% set aligned = pair in ["I2I", "A2A"] %}
{% set media = output != "text" %}
{% set dvc = cookiecutter.data_versioning == "dvc" %}
{% set files = pair != "T2T" %}
## What it does

This is a **{{ pair }}** project ({{ input }} to {{ output }}): it learns to turn {{ {"text": "a text", "image": "an image", "audio": "a sound"}[input] }} into {{ {"text": "a text", "image": "an image", "audio": "a sound"}[output] }} from paired examples, in this
direction only.

`{{ input }} → encoder → sequence of vectors → decoder → {{ output }}`

{% if output == "text" %}
The encoder and the decoder are small transformers. The decoder writes one byte after another.
{% else %}
The encoder is a small transformer. The decoder starts from noise and changes it step by step, which it learns
with conditional flow matching.{% if output == "audio" %} It creates a log-mel spectrogram, and Griffin-Lim estimates the sound from it.{% endif %}

{% endif %}

> **Models trained from scratch are for testing the pipeline and for small, simple domains.** They won't produce
> natural speech, realistic photos or fluent text.{% if pretrained %} For that, use a pretrained model and a GPU.{% endif %}


## Data

```text
data/raw/
├── manifest.csv
{% if input != "text" %}
{{ "├──" if media else "└──" }} inputs/
{% endif %}
{% if media %}
└── outputs/
{% endif %}
```

`manifest.csv` has one row for each pair: `pair_id`, `input_id`, {{ "`input_text`" if input == "text" else "`input_path`" }} and {{ "`output_text`" if output == "text" else "`output_path`" }}, and a group column if the
pairs are not independent. An input with several good outputs has several rows with the same `input_id`.{% if "text" in [input, output] %} Long
texts can be UTF-8 files instead: use {{ "`input_path`" if input == "text" else "`output_path`" }}{% if pair == "T2T" %} or `output_path`{% endif %}.{% endif %} Paths are relative to the folder `inputs` or `outputs`.

`make data` checks both sides and writes `reports/data_report.json`: missing sides, unreadable files, duplicates,
near-duplicates, inputs with several outputs, and everything that is resized or cut off. It never deletes or
repairs anything. The limits are under `preprocessing` in `configs/training.yaml`.

Without paired examples, this project cannot train a model.

## Synthetic pairs

The demo shows 12 concepts, four colors in three shapes, in every resource.{% if "audio" in [input, output] %} In a sound, the color is the
pitch and the shape is the number of pulses.{% endif %} A simple reader recognizes the concept in an output, so
`concept_accuracy` shows whether the model has learned it. Guessing gives about 8%.{% if output == "text" and input != "text" %} The other words of each
sentence, such as the name, cannot be known from the input, so the error rates of the demo stay high.{% endif %}


## Evaluation

`make evaluate` generates outputs for a fixed sample of the test inputs, with a fixed seed. `reports/run.json` has:

{% if output == "text" %}
- **Metrics:** chrF{% if pair == "A2T" %}, word and character error rate{% endif %}, and exact matches if only one answer is right.
{% elif aligned %}
- **Metrics:** {{ "mean absolute error, PSNR and SSIM" if output == "image" else "log-mel distance and SI-SDR" }} if the pairs are aligned. Otherwise only a distance, for information.
{% else %}
- **Metrics:** the distance to the real output, for information only: a good output can look or sound different.
  People decide about the quality.
{% endif %}
- **Baselines:** the output of the most similar training input{% if input == output %}, and the unchanged input{% endif %}.
- **Wrong-input check:** the outputs are generated again with the inputs of other pairs. If the score stays about the
  same, the model ignores its input.
- **Copying check:** the IDs of outputs that are almost identical to a training output.

## Human review

`make review` opens a local page with inputs and outputs of the model, the baseline and the real data, in random order.
It does not say which is which. A person scores each one from 1 to 5, and the scores are saved in
`reports/review/scores.csv`. Nothing leaves this computer.{% if media %} In a `ready` project, `make promote` needs a complete review
of the same model.{% endif %}


## Generated files

`make predict` writes to `data/generated/<run_id>/`. Its `manifest.csv` has the input ID, the model version, the seed, the
generation settings and `synthetic: true`.{% if media %} The files are marked in their metadata too.{% endif %} Do not remove these marks: people
must be able to know that an output is generated. `make data` refuses generated pairs as training data unless
`generated_training_data_allowed` is `true` in the brief.

{% if pretrained %}
## Pretrained models

| Pair | Approach |
|---|---|
| {{ pair }} | {{ {"T2T": "a language model that writes the output after the input, with LoRA", "I2T": "an image-and-text model with LoRA", "A2T": "a speech recognition model such as Whisper, with LoRA or fully trained", "T2I": "a Stable Diffusion model with LoRA"}[pair] }} |

1. Compare candidates by license, size, {{ {"T2T": "languages", "I2T": "domain", "A2T": "languages", "T2I": "domain"}[pair] }} and training data. Read the model card: can the license be used for this
   project, and may the training data overlap with your test data?
2. Set `model.source: pretrained` in `configs/training.yaml`, with the model ID and the full commit hash. Names that can
   move, such as `main`, are rejected. Lower `learning_rate`, for example to 0.0001.
3. Run `make fetch-model`. It shows the model, its size and its license, and asks before it downloads. It is the only
   command that downloads a model; all others work offline.
4. Add the model ID, the commit and the license to `reports/model-card.md`.

Only `safetensors` files are loaded, and code that comes with a model never runs. Only the trained part is saved, with the
ID and commit of its base model.{% if pair == "T2I" %} A safety checker that comes with the model stays on, and images that it blocks are black.{% endif %}


{% endif %}
Training saves its state in `models/checkpoints`. If it is interrupted, run the same command again to continue.

