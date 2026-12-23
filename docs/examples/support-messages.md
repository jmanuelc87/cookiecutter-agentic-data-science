# Example 4: support messages

## The situation

The support team of a fictional company answers messages in the order in which they arrive. Urgent ones wait too long. The
team has marked old messages, in Spanish and English, as urgent or not, and wants to read the urgent ones first.

!!! note "This is text, not a table"

    The messages also have columns, such as the customer and the date, but almost all the information is in the text. If
    the text were only one of many useful columns, `tabular` would be the better
    [data type](../all-options.md#data_type).

## Ask an agent

Clone the template and open it in your coding agent, as in the [quickstart](../index.md#quickstart). Then paste this:

```{ .text .wrap }
--8<-- "examples/support-messages/request.md"
```

## The answers

The agent turns the request into this file:

```json
--8<-- "examples/support-messages/answers.json"
```

| Not a default | Reason |
|---|---|
| `project_name`, `description`, `author_name` | given in the request |
| `data_type`: `text` | the information is in the messages |

`framework` keeps its default, `sklearn`. It is the better start for text: it is fast, and often as good as a network.
`license` is `none`, which is also the default. The request says so, and an agent should ask if it does not.

## Run it

The agent runs these commands in the template folder. You can also run them yourself:

```console
--8<-- "generated/output/support-messages.txt"
```

The path depends on where you cloned the template.

The template's tests generate this combination of options, but do not train it. The agent therefore runs `make setup`,
`make check` and `make pipeline` before it changes anything.
[What is tested](../data-types/index.md#what-is-tested) lists the combinations.

## What you get

`samples.py` contains everything about texts: reading, checking, cleaning and creating them.

```text
--8<-- "generated/trees/support-messages.txt"
```

## The project brief

A completed brief for this case. The comments show who gave each fact:

```yaml
--8<-- "examples/support-messages/project_brief.yaml"
```

The split is by customer. If messages of one customer were in both training and test data, the model could recognize the
customer instead of the urgency. The numbers are decisions of the fictional team, not results.

## What happens next

**A person puts the messages** in `data/raw/manifest.csv`, one row for each message:

```text
sample_id,text,customer_id,language,urgent
m-0001,"No puedo entrar en mi cuenta y la reunión empieza ya",c-17,es,1
m-0002,"Where can I download my invoice?",c-23,en,0
```

**The agent starts with:**

1. `data-schema`: describe the columns, and create similar messages without real names.
2. `data-loading`: delete the `demo_data` step in `dvc.yaml`, run `make data` and show `reports/data_report.json`.
3. `error-analysis`: compare the errors in Spanish and English.

It works with the manifest's columns, the reports and synthetic messages. It must not open or print real messages without
approval.

**Run after each task**, and at the end:

```bash
make check
make pipeline
make docs
```

**A person decides:**

- what counts as urgent, and whether two people agree on it
- what to do with duplicates in the report, such as automatic messages
- whether the errors in both languages are acceptable
- who may have the trained model, because it contains words from the messages
- whether to run `make promote`

The guide to [text](../data-types/text.md) explains the settings.
