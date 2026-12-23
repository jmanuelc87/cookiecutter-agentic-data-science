# Images, text and audio

A project works with one [data type](../all-options.md#data_type). With `tabular`, each example is a row of a
table. With `image`, `text` or `audio`, each example is one file or one text, with one label, one number, one
score or one group. The commands, reports and tasks are the same.

## Which one to choose

- A table with one column of free text is usually `tabular`. If most of the information is in the text, use `text`.
- Numbers that were already calculated from images or recordings are `tabular`.
- For text, start with `sklearn`. Use `pytorch` if you want deep learning or the simple model is not good enough.

A project cannot combine two data types. To turn one text, image or sound into another, use
[Resource to resource](../r2r/index.md).

## Valid combinations

| `data_type` | `sklearn` | `pytorch` |
|---|---|---|
| `tabular` | all five tasks | all except clustering |
| `text` | all except forecasting | all except forecasting |
| `image` | not available | all except forecasting |
| `audio` | not available | all except forecasting |

`scripts/generate.py` rejects the others and names the closest valid choice.

Not supported: object detection, segmentation, reading text in images, identification of faces or speakers, video, streaming, and tools
for labeling.

## What is tested

Five combinations are fully tested: a project is installed and trained, and every command runs.

| Task | `data_type` | `framework` |
|---|---|---|
| `classification` | `tabular` | `sklearn` |
| `regression` | `audio` | `pytorch` |
| `forecasting` | `tabular` | `sklearn` |
| `anomaly_detection` | `image` | `pytorch` |
| `clustering` | `text` | `sklearn` |

The other 20 are generated, and their files, syntax and style are checked, but their models are never trained
by the tests. If you use one of them, run `make setup`, `make check` and `make pipeline` before you change
anything. This tests one combination completely, before you generate a project:

```bash
uv run scripts/full_test.py --data-type text --task classification --framework pytorch
```

## Your files

```text
data/raw/
├── manifest.csv
└── files/
    ├── site-a/0001.png
    └── site-b/0002.png
```

`manifest.csv` has one row for each example:

```text
sample_id,path,patient,label
a-0001,site-a/0001.png,p-17,0
b-0002,site-b/0002.png,p-23,1
```

- `sample_id` is unique.
- `path` is relative to `data/raw/files`. For texts, a column `text` can replace it, and then no files are needed.
- Add the columns that the project needs: the label or number, the group, the time.

`make data` checks every file. It stops at missing, empty, unreadable or duplicate files, and warns about files
that the manifest does not list and about near-duplicates. The result is in `reports/data_report.json`, with
counts and IDs. It never deletes or repairs a file.

With DVC, record the versions like this. Adding all of `data/raw` fails, because Git tracks a file in it:

```bash
uv run --no-sync dvc add data/raw/manifest.csv data/raw/files
```

## Keep similar samples together

The main risk is that nearly the same sample is in both training and test data: two photos of one patient, or two
recordings of one speaker. The score then looks much better than it is. The brief therefore asks for the group column
that must stay together. If there is none, a person must confirm that the samples are independent.

Original files are split first. Crops, segments and other parts of one file stay on the same side.

## Privacy

The brief asks whether the data shows, names or records people, who allows its use, and where it comes from. Reports,
tracking and documentation contain IDs and numbers, not samples. `examples_in_local_reports` allows a few examples
in `reports/examples` on your machine. They are never uploaded, committed or shown on the project's site.

## Pretrained models

With `pytorch`, a small network is trained from scratch by default. You can instead start from a model on
[Hugging Face](https://huggingface.co/models). The template recommends none. Compare candidates by:

- **License:** does it allow the use of your project?
- **Size:** can your machine run it?
- **Language or domain:** was it trained on something similar to your data?
- **Training data:** is it described, and may it contain your test data?

Then set the model ID and the full commit hash in `configs/training.yaml`. **A person runs `make fetch-model`**, which
shows the size and the license, and asks before it downloads. All other commands work offline.

| `mode` | What is trained | For |
|---|---|---|
| `head` | a new output layer | small datasets, CPU |
| `fine_tune` | the whole model, with a lower learning rate | larger datasets, GPU; classification and regression only |

Always compare the result with `baseline_simple`, a small scikit-learn model that every such project has.
