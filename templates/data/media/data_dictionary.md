{% set task = cookiecutter.task %}
{% set type = cookiecutter.data_type %}
Each row of `data/raw/manifest.csv` describes one {{ {"image": "image", "text": "text", "audio": "recording"}[type] }}.

| Column | Type | Meaning | Missing values | Known at prediction time |
|---|---|---|---|---|
| `sample_id` | text | Unique ID; not a feature | no | yes |
{% if type == "text" %}
| `text` | text | The text itself. Use the column `path` instead if the texts are in UTF-8 files in `data/raw/files` | no | yes |
{% else %}
| `path` | text | File, relative to `data/raw/files` | no | yes |
{% endif %}
| `demo_group` | text | Samples made together; they always stay on the same side of a split | no | yes |
{% if type == "text" %}
| `language` | text | Language: `en` or `es`; only used to analyze errors | no | yes |
{% else %}
| `source` | text | Fictional {{ {"image": "camera", "audio": "microphone"}[type] }}; only used to analyze errors | no | yes |
{% endif %}
{% if task == "classification" %}
| `demo_label` | number | **Target:** {{ {"image": "1 for a circle, 0 for a square", "text": "1 for a good opinion, 0 for a bad one", "audio": "1 for a tone with overtones, 0 for a pure tone"}[type] }} | no | **no** |
{% elif task == "regression" %}
| `{{ cookiecutter.__demo_target }}` | number | **Target:** {{ {"image": "diameter of the shape, in pixels", "text": "rating from 0 to 10", "audio": "pitch of the tone, in hertz"}[type] }} | no | **no** |
{% elif task == "anomaly_detection" %}
| `demo_is_unusual` | number | **Label:** 1 for {{ {"image": "images with bright stripes", "text": "error messages between opinions", "audio": "recordings with bursts of noise"}[type] }}, otherwise 0; only for evaluation | no | **no** |
{% endif %}

## Descriptions

`make data` measures these values and adds them to `data/interim/dataset.csv`. They are never features.

| Column | Meaning |
|---|---|
| `content_sha256` | Hash of the content; equal for identical samples |
| `fingerprint` | Compared to find samples that are almost the same; `samples.py` explains the method |
{% if type == "image" %}
| `width`, `height`, `aspect_ratio` | Size in pixels after turning the image upright, and width divided by height |
{% elif type == "text" %}
| `characters`, `words` | Length before the text is cut off |
{% else %}
| `duration_seconds`, `sample_rate`, `channels`, `loudness_db` | Properties of the original file |
{% endif %}

## Features

The model sees only the {{ {"image": "pixels", "text": "text", "audio": "sound"}[type] }}, prepared with the settings under `preprocessing` in `configs/training.yaml`.
{% if task in ["anomaly_detection", "clustering"] %}

## Outputs

| Column | Meaning |
|---|---|
{% if task == "anomaly_detection" %}
| `score` | Anomaly score. Higher means more unusual; the unit has no meaning |
| `alert` | Whether the score is above the threshold saved with the model |

`data/processed/review.csv` lists the test samples with the highest scores.
{% else %}
| `group` | Number of the group. Group 1 is the largest group in the training data |
| `distance` | Distance to the center of the group. Large means a poor fit |

Group numbers are not comparable between model versions.
{% endif %}
{% endif %}
