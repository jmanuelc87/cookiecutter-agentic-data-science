# Example 5: part defects

## The situation

A fictional factory takes a photo of every metal part. Almost all parts are good, and people cannot look at every photo. The
quality team wants to see the few photos that look unusual.

!!! note "This is anomaly detection, not classification"

    Only a few defects are known, and new kinds can appear. The model therefore learns what most parts look like, and
    gives a high score to photos that differ. With many reliable examples of each defect, choose the
    `classification` [task](../all-options.md#task) instead.

## Ask an agent

Clone the template and open it in your coding agent, as in the [quickstart](../index.md#quickstart). Then paste this:

```{ .text .wrap }
--8<-- "examples/part-defects/request.md"
```

## The answers

The agent turns the request into this file:

```json
--8<-- "examples/part-defects/answers.json"
```

| Not a default | Reason |
|---|---|
| `project_name`, `description`, `author_name` | given in the request |
| `data_type`: `image` | each example is one photo |
| `task`: `anomaly_detection` | there are few known defects, and new kinds can appear |
| `framework`: `pytorch` | images need it |
| `docs`: `none` | the request does not want a documentation site |

The request asks for one result for each photo. If it asked where the defect is, the agent would have to say that the
template cannot do this.

## Run it

The agent runs these commands in the template folder. You can also run them yourself:

```console
--8<-- "generated/output/part-defects.txt"
```

The path depends on where you cloned the template.

## What you get

`samples.py` contains everything about images. `modeling/encoder.py` has the layers of the network, and
`modeling/pretrained.py` can load a pretrained model, if a person approves one.

```text
--8<-- "generated/trees/part-defects.txt"
```

## The project brief

A completed brief for this case. The comments show who gave each fact:

```yaml
--8<-- "examples/part-defects/project_brief.yaml"
```

The split is by batch, because parts of one batch look almost the same. The numbers are decisions of the fictional team, not
results.

## What happens next

**A person puts the photos** in `data/raw/files`, and lists them in `data/raw/manifest.csv`:

```text
sample_id,path,batch_id,defect
p-0001,2026-03/0001.png,b-104,0
p-0002,2026-03/0002.png,b-104,1
```

Then the versions are recorded with DVC, after the `demo_data` step in `dvc.yaml` is deleted:

```bash
uv run --no-sync dvc add data/raw/manifest.csv data/raw/files
```

**The agent starts with:**

1. `data-schema`: describe the columns, and draw synthetic parts, some with a defect.
2. `features`: choose the image size. The demo uses 32 x 32 pixels, in which a small scratch disappears.
3. `augmentation`: keep only small shifts and noise. The brief forbids mirrored and rotated photos.

**Run after each task**, and at the end:

```bash
make check
make pipeline
```

`data/processed/review.csv` then lists the photos with the highest scores. Because the brief allows it, some of them are
copied to `reports/examples`. They stay on this machine.

### Alerts are findings, not proof

- **A high score means unusual, not defective.** Dust or another light also looks unusual.
- **A defect that looks normal is not found.** A crack inside the part is not in the photo.
- **The network may not be worth it.** Compare it with `baseline_simple`, which sees only 8 x 8 gray pixels.

**A person decides:**

- whether each flagged part really has a defect
- whether checking 2 of 100 parts is still the right number
- when to train again, for example after a change of the lamp
- whether to use a pretrained model, and to run `make fetch-model`
- whether to run `make promote`

The guide to [images](../data-types/images.md) explains the settings.
