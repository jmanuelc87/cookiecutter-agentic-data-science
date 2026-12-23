{% set type = cookiecutter.data_type %}
{% set one = {"image": "image", "text": "text", "audio": "recording"}[type] %}
{% set many = one ~ "s" %}
{% set network = cookiecutter.framework == "pytorch" %}
## Data

`data/raw/manifest.csv` has one row for each {{ one }}: a unique `sample_id`, {% if type == "text" %}the `text` itself{% else %}the `path` of its file{% endif %}, and the
columns that the project needs, such as the group.{% if type == "text" %} Long texts can be UTF-8 files instead: use the column
`path` in place of `text`.{% endif %} Files are in `data/raw/files`, and every `path` is relative to that folder.
Absolute paths, `..` and links that lead outside are rejected.

`make data` checks every {{ one }} and writes `reports/data_report.json` with counts and sample IDs. It stops at
missing, empty, unreadable and duplicate files, and it warns about unlisted files and near-duplicates.
It never deletes or repairs anything: decide for each problem, then change the manifest.

{% if type == "image" %}
- **Preparation:** images are turned upright with their EXIF orientation, converted to one color mode, and
  fitted to one size. Transparent areas become white. Larger images than `maximum_pixels` are rejected.
- **Near-duplicates:** images whose difference hash differs in at most 6% of 64 bits. This finds copies in
  another size or format, but not crops or rotations.
- **Metadata:** images that the project writes contain no metadata, such as the GPS position.
{% elif type == "text" %}
- **Preparation:** texts must be UTF-8; other encodings are reported, not guessed. By default accents, case,
  numbers and punctuation stay as they are. Longer texts than `maximum_characters` are cut off and counted.
- **Near-duplicates:** texts with the same words, whatever their case, accents and punctuation.
- **Privacy:** the saved model contains words from the training texts. Share it only if the texts may be
  shared.
{% else %}
- **Formats:** WAV, FLAC, OGG and MP3. Recordings become mono with one sample rate, both set in the
  configuration. `make data` reports silent, clipped and very short recordings.
- **Length:** the model sees clips of `clip_seconds`. Short recordings are filled with silence. For long ones,
  `long_files` chooses between averaging the results of all segments and using only the center.
- **Near-duplicates:** recordings whose spectrograms rise and fall alike: at most 25% of 512 comparisons of
  neighboring bands differ. This finds copies in another format or volume, but not cuts.
{% endif %}

The settings are under `preprocessing` in `configs/training.yaml`.{% if type != "text" %} Prepared {{ many }} are kept in
`data/interim/cache`. They are prepared again when the file or a setting changes.{% endif %}

{% if network %}

## Pretrained models

By default, a small network is trained from scratch. To start from a model on Hugging Face instead:

1. Compare candidates by license, size, {{ {"image": "domain", "text": "languages", "audio": "domain, for example speech or music"}[type] }} and training data. Read the model card: can the license be
   used for this project, and may the training data overlap with your test data?
2. Set `model.source: pretrained` in `configs/training.yaml`, with the model ID and the full commit hash.
   Names that can move, such as `main`, are rejected.
3. Run `make fetch-model`. It shows the model, its size and its license, and asks before it downloads.
   It is the only command that downloads a model; all others work offline.
4. Add the model ID, the commit and the license to `reports/model-card.md`. `reports/run.json` records them
   too.

{% if cookiecutter.task in ["classification", "regression"] %}
`mode: head` trains only a new output layer and is fast on a CPU. `mode: fine_tune` changes the whole model
with a lower learning rate and usually needs a GPU.
{% else %}
Only `mode: head` is possible: without a target there is nothing to fine-tune the model for. The project
works with the values that the model calculates for each {{ one }}.
{% endif %}
Only `safetensors` files are loaded, and code that comes with a model never runs. The preparation settings
of the pretrained model replace the ones under `preprocessing`, except for {{ {"image": "`maximum_pixels`", "text": "the cleaning", "audio": "`mono` and `long_files`"}[type] }}. Models with
an encoder and a decoder, such as {{ {"image": "those that write captions", "text": "T5", "audio": "Whisper"}[type] }}, are not supported.

Training saves its state after every epoch in `models/checkpoints`. If it is interrupted, run the same
command again to continue.

{% endif %}
