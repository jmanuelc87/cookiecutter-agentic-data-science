# Images

Use `data_type: image` with `framework: pytorch` for one result per image. Start from
`examples/image-classification.json`. [Images, text and audio](index.md) explains the manifest, the splits and pretrained
models.

| Task | Default model | Demo data |
|---|---|---|
| `classification` | small convolutional network | circles and squares |
| `regression` | small convolutional network | diameter of a shape |
| `anomaly_detection` | convolutional autoencoder | shapes, some with bright stripes |
| `clustering` | k-means on the values of an autoencoder | shapes in four colors |

The demo images have 32 x 32 pixels. The simple baseline sees only 8 x 8 gray pixels.

## Preparation

Every image is turned upright with its EXIF orientation, converted to one color mode and fitted to one size.
Transparent areas become white. Set this in `configs/training.yaml`:

| Setting | Meaning |
|---|---|
| `color_mode` | `RGB` or `L`, which is gray |
| `height`, `width` | size that the network sees |
| `fit` | `crop` cuts off the edges, `pad` adds borders, `stretch` distorts |
| `maximum_pixels` | larger images are rejected |

A larger size shows more detail, but takes longer to train. Check that small but important details survive.

## Augmentation

By default, training images are only shifted a little and get some noise. Flips, rotations and color changes can
change the meaning: a rotated 6 is a 9, and the heart is on the left. **A person decides** whether to add them.

## Check the result

`reports/error_analysis.json` shows the errors by size, aspect ratio and, if you have the columns, source. A model that
works for one camera only may have learned the camera.

Near-duplicates are found with a difference hash of 64 bits. It finds copies in another size or format, but not crops or
rotations.
