| Column | Type | Meaning | Missing values | Known when scoring |
|---|---|---|---|---|
| `demo_payment_id` | text | Unique ID of the payment; not a feature | no | yes |
| `channel` | text | Where the payment was made: web, app or phone | no | yes |
| `amount` | number | Amount paid, in euros | no | yes |
| `items` | number | Items in the order | no | yes |
| `parcel_weight_kg` | number | Weight of the parcel | no | yes |
| `packing_minutes` | number | Time needed to pack the parcel | no | yes |
| `hours_since_last_payment` | number | Hours since the previous payment; missing for the first one | yes | yes |
| `demo_review_note` | text | Note written during a later review | yes | **no** |
| `demo_is_anomaly` | number | **Label:** 1 for injected anomalies, otherwise 0; only for evaluation | no | **no** |

## Features

| Feature | Meaning |
|---|---|
| `log_amount` | Logarithm of `amount` plus one |

## Outputs

| Column | Meaning |
|---|---|
| `score` | Anomaly score. Higher means more unusual; the unit has no meaning |
| `alert` | Whether the score is above the threshold saved with the model |

`data/processed/review.csv` lists the test rows with the highest scores. It contains row IDs, so it is not
committed and not sent to the tracking tool.
