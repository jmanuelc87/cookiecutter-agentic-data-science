| Column | Type | Meaning | Missing values | Known when forecasting |
|---|---|---|---|---|
| `demo_store` | text | ID of the store, which names the series; not a feature | no | yes |
| `demo_date` | date | Day of the sales, in the time zone of the brief | no | yes |
| `promotion` | number | 1 if a promotion runs on that day, otherwise 0 | no | yes, planned in advance |
| `demo_units_returned` | number | Units returned later | yes | **no** |
| `demo_units_sold` | number | **Target:** units sold on that day | no | only up to the origin |

Every series needs one row for each period. Missing periods are an error, because only a person can say
what they mean. For `make predict`, the input also has rows for the next `horizon` periods, without a
target, if the brief lists columns that are known in advance.

## Features

Each row of `train.csv` and `test.csv` is one forecast: a series, an origin and a step. The origin is the
last period whose value is known.

| Column | Meaning |
|---|---|
| `origin` | Forecast origin; not a feature |
| `level`, `scale` | Mean and spread of the last 14 values. They turn predictions into units; not features |
| `step` | How many periods after the origin the predicted period is |
| `lag_0` to `lag_13` | Last 14 values; `lag_0` is the value at the origin |
| `recent_mean`, `window_minimum`, `window_maximum` | Mean of the last 7 values, and range of the last 14 |
| `seasonal_lag` | Latest known value at the same point of the season |
| `day_of_week`, `day_of_month`, `month`, `hour` | Calendar of the predicted period |
| `<column>_at_target` | Value in the predicted period, for columns that are known in advance |
| `<column>_at_origin` | Value at the origin, for every other column |

Past values are measured from `level` in units of `scale`.
