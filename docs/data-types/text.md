# Text

Use `data_type: text` for one result per text. Start from `examples/text-classification.json`.
[Images, text and audio](index.md) explains the manifest, the splits and pretrained models.

| Task | `sklearn` | `pytorch` | Demo data |
|---|---|---|---|
| `classification` | TF-IDF and logistic regression | small embedding model | good and bad opinions |
| `regression` | TF-IDF and ridge regression | small embedding model | rating from 0 to 10 |
| `anomaly_detection` | Isolation Forest on reduced TF-IDF | autoencoder | opinions, with some error messages |
| `clustering` | k-means on reduced TF-IDF | k-means on the values of an autoencoder | four subjects |

The demo texts are short Spanish and English sentences. Prefer `sklearn`: it is fast, and often as good.

## Preparation

Texts are read as UTF-8. A file with another encoding is reported, not guessed. Cleaning is small on purpose, because
accents, case, numbers and punctuation often carry meaning:

| Setting | Default |
|---|---|
| `unicode_form` | `NFC`, so that the same letter is always stored in the same way |
| `collapse_whitespace` | `true` |
| `lowercase` | `false` |
| `maximum_characters` | `2000`; `make data` reports how many texts are cut off |

A pretrained model has its own limit in tokens, and training reports how many texts it cuts off.

State the languages in the brief. A model for one language says little about another.

## Check the result

`reports/error_analysis.json` shows the errors by length and, if you have the column, language.

Near-duplicates are texts with the same words, whatever their case, accents and punctuation. Other wording is not found.

!!! warning "The model contains words from your texts"

    The vocabulary of a trained model comes from the training texts, and can contain names. Treat the model
    like the texts themselves. It is part of what `run_data_allowed` in the brief permits to upload.
