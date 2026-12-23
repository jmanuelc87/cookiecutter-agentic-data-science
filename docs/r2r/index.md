# Resource to resource

An `r2r` project learns to turn an input into an output from paired examples. A resource is a text, an image or a sound. Each
project trains one pair in one direction.

| Input ↓ / output → | Text | Image | Audio |
|---|---|---|---|
| **Text** | T2T: translate a sentence | T2I: draw what a text describes | T2A: play the sound that a text names |
| **Image** | I2T: write a caption | I2I: remove noise from a scan | I2A: make a sound that fits a picture |
| **Audio** | A2T: transcribe a recording | A2I: draw what a sound stands for | A2A: remove noise from a recording |

```json
{
  "project_name": "Workshop Notes",
  "task": "r2r",
  "input_resource": "audio",
  "output_resource": "text",
  "framework": "pytorch"
}
```

## Is it the right task?

- **If the output is a fixed label or a number**, use `classification` or `regression`. They are simpler and easier to check.
- **If you have no paired examples**, this template cannot train the model.
- **If you need natural speech, realistic photos or fluent text**, you need a pretrained model and a GPU. A model trained from
  scratch is for testing the pipeline and for small, simple domains.

Not supported: several pairs in one model, several inputs at once, chat, preference training, video, streaming, and long audio
or documents.

To start, [ask an agent](text-to-image.md) for a project. That page has a complete prompt for text to image.

## The model

`input → encoder → sequence of vectors → decoder → output`

There is one encoder for each input and one decoder for each output, and a project contains only the two that it needs. The
text decoder writes one byte after another. Images and sounds start as noise that the decoder changes step by step, which it
learns with conditional flow matching. A sound is created as a log-mel spectrogram and then estimated with Griffin-Lim.

For pairs that match position by position, such as a noisy and a clean image, `model.aligned_pairs` also gives the input
directly to the decoder.

### Pretrained models

| Pair | Approach |
|---|---|
| T2T | language model with LoRA |
| I2T | image-and-text model with LoRA |
| A2T | speech recognition model, fully trained or with LoRA |
| T2I | Stable Diffusion model with LoRA |

You choose the model, and `make fetch-model` asks before it downloads. The project needs a full commit hash, loads only
`safetensors` files and never runs code from a model. A safety checker that comes with the model stays on. For the other five
pairs, `CUSTOMIZE.md` in the project explains how to add one.

The tests use tiny random models. Real pretrained models and training on a GPU are not tested automatically.

## Data

```text
data/raw/
├── manifest.csv
├── inputs/
└── outputs/
```

The manifest has one row for each pair: `pair_id`, `input_id`, `input_path` or `input_text`, and `output_path` or
`output_text`. An input with several good outputs has several rows with the same `input_id`.

`make data` checks both sides and reports missing sides, damaged files, duplicates, and what is resized or cut off. Pairs with
the same input or the same output always stay in the same part of the split.

## Is the model good?

A low loss does not show that outputs are good. `make evaluate` therefore generates outputs for test inputs and reports:

- **Metrics** that fit the output, such as chrF for text. For images and sounds that can have many good versions, a distance is
  only information.
- **A baseline:** the output of the most similar training input.
- **The wrong-input check:** the model receives the input of another pair. If the score stays about the same, it ignores its
  input.
- **The copying check:** the IDs of outputs that are almost identical to a training output.

### Human review

`make review` opens a page on your computer with outputs of the model, the baseline and the real data, in random order. It does
not say which is which. A person scores them, and nothing leaves the computer. For images and sounds, `make promote` needs a
complete review once the project uses real data.

## Rights, consent and generated files

- The brief asks for the source, the license and the permission of the inputs and of the outputs, separately.
- If real people's voices, faces or writing appear, the brief is only valid with their documented consent to train a model
  that can imitate them.
- `make predict` writes to `data/generated/`, never to the raw data. The manifest says `synthetic: true`, and images and sounds
  are marked in their metadata.
- Training on generated files is refused unless the brief allows it.
