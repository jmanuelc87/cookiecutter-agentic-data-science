| Column | Type | Meaning | Missing values |
|---|---|---|---|
| `demo_customer_id` | text | Unique ID of the customer; not a feature | no |
| `visits_per_month` | number | Average number of visits per month | no |
| `basket_value` | number | Average amount of one purchase, in euros | yes |
| `discount_share` | number | Share of purchases with a discount, from 0 to 1 | no |
| `days_since_visit` | number | Days since the last visit | no |
| `channel` | text | Where the customer buys most often: web, app or store | no |
| `newsletter` | number | 1 if the customer gets the newsletter, otherwise 0; not listed as a feature | no |

## Features

Only the columns under `features` in `project_brief.yaml` decide the groups. IDs are never used.

| Feature | Meaning |
|---|---|
| `log_basket_value` | Logarithm of `basket_value` plus one; available, but not used by default |

## Outputs

| Column | Meaning |
|---|---|
| `group` | Number of the group. Group 1 is the largest group in the training data |
| `distance` | Distance to the center of the group, in scaled features. Large means a poor fit |

Group numbers are not comparable between model versions: after training again, group 2 can hold other
rows. Compare `reports/group_profiles.md` instead.
