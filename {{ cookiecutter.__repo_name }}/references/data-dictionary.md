# Data dictionary

<!-- AGENT:EXTEND data-dictionary -->

This describes the synthetic demo dataset. Each row is one fictional customer. The checks for these
columns are in `SCHEMA` in `dataset.py`. Never add real data rows to this file.

| Column | Type | Meaning | Missing values | Known at prediction time |
|---|---|---|---|---|
| `demo_customer_id` | text | Unique ID of the customer; not a feature | no | yes |
| `region` | text | Sales region: north, south, east or west | no | yes |
| `plan` | text | Current plan: basic, plus or premium | no | yes |
| `tenure_months` | number | Months since the customer joined | no | yes |
| `monthly_spend` | number | Amount paid last month | yes | yes |
| `support_tickets` | number | Support tickets in the last year | no | yes |
{% if cookiecutter.task == "classification" %}
| `demo_cancel_reason` | text | Reason given when cancelling | yes | **no** |
| `demo_churned` | number | **Target:** 1 if the customer cancelled, otherwise 0 | no | **no** |
{% else %}
| `demo_next_month_items` | number | Items on the next invoice | no | **no** |
| `demo_next_month_spend` | number | **Target:** amount paid next month | no | **no** |
{% endif %}

## Features

| Feature | Meaning |
|---|---|
| `tickets_per_year` | Support tickets divided by years as a customer, plus one |
| `log_monthly_spend` | Logarithm of `monthly_spend` plus one |
