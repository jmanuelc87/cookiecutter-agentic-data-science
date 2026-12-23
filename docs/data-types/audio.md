# Audio

Use `data_type: audio` with `framework: pytorch` for one result per recording. Start from
`examples/audio-regression.json`. [Images, text and audio](index.md) explains the manifest, the splits and pretrained
models.

| Task | Default model | Demo data |
|---|---|---|
| `classification` | small convolutional network | pure tones and tones with overtones |
| `regression` | small convolutional network | pitch of a tone |
| `anomaly_detection` | convolutional autoencoder | tones, some with bursts of noise |
| `clustering` | k-means on the values of an autoencoder | low and high tones, steady and pulsing |

All models see a log-mel spectrogram, a picture of the energy by pitch and time. The simple baseline sees only the average
energy of each band.

## Preparation

WAV, FLAC, OGG and MP3 files work. Set this in `configs/training.yaml`:

| Setting | Meaning |
|---|---|
| `sample_rate` | every recording is converted to this rate; half of it is the highest pitch that the model can hear |
| `mono` | `average` of the channels, or `first_channel` |
| `mel_bands`, `window`, `hop` | detail of the spectrogram |
| `clip_seconds` | length that the network sees; shorter recordings are filled with silence |
| `long_files` | `segments` averages the results of all clips of a file, `center` uses only the middle |

`make data` warns about silent, clipped and very short recordings.

## Augmentation

By default, only the volume and a little noise change in training. Another speed or pitch can change the meaning, for
example of a warning tone. **A person decides** whether to add them.

## Check the result

`reports/error_analysis.json` shows the errors by duration and, if you have the column, source. A model can learn the
microphone or the room instead of the sound.

Near-duplicates are recordings whose spectrograms rise and fall in the same places. This finds copies in another format or
volume, but not cuts.
