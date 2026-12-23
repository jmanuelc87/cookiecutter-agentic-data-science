# Example 3: customer segments

## The situation

The marketing team of a fictional shop has four customer segments: new, loyal, occasional and at risk. It has labeled
some customers by hand, but this takes too long. The team wants a small project that labels the remaining customers.

!!! note "This is a classification, not clustering"

    Here people have already defined the segments and labeled examples, so a model can learn them. To find groups
    without labels, choose the `clustering` [task](../all-options.md#task) instead.

## Ask an agent

Clone the template and open it in your coding agent, as in the [quickstart](../index.md#quickstart). Then paste this:

```{ .text .wrap }
--8<-- "examples/customer-segments/request.md"
```

## The answers

The agent turns the request into this file:

```json
--8<-- "examples/customer-segments/answers.json"
```

| Not a default | Reason |
|---|---|
| `project_name`, `description`, `author_name` | given in the request |
| `data_versioning`: `none` | the request does not want a data versioning tool |
| `docs`: `none` | the request does not want a documentation site |

`license` is `none`, which is also the default. The request says so, and an agent should ask if it does not.

## Run it

The agent runs these commands in the template folder. You can also run them yourself:

```console
--8<-- "generated/output/customer-segments.txt"
```

The path depends on where you cloned the template.

## What you get

This is the smallest project. There is no `dvc.yaml`, `mkdocs.yml`, `docs/` or `LICENSE`. The `Makefile` defines the
pipeline instead of DVC.

```text
--8<-- "generated/trees/customer-segments.txt"
```

## The project brief

A completed brief for this case. The comments show who gave each fact:

```yaml
--8<-- "examples/customer-segments/project_brief.yaml"
```

The numbers are decisions of the fictional team, not results.

## What happens next

**The agent starts with:**

1. `data-schema`: describe the columns, with the four segments as the allowed values of the target.
2. `data-loading`: load the labeled customers for training, and the others as the file for prediction.
3. `error-analysis`: show the results for each segment, not only the average.

**Run after each task**, and at the end:

```bash
make check
make pipeline
```

After a person has approved the model, `make predict` labels the remaining customers.

### Why people must review the segments

A score cannot tell you whether the segments are right:

- **The labels are opinions.** Two people may put the same customer in different segments. The model learns the habits of
  the person who labeled, including mistakes.
- **A good average can hide a bad segment.** If few customers are at risk, the model can miss most of them and still
  look good.
- **The model always answers.** It puts every customer in one of the four segments, even one that fits none.
- **Customers change.** Segments that made sense last year may not fit today.

**A person decides:**

- whether two people agree on the labels, before the model learns from them
- whether a sample of each predicted segment looks right to the marketing team
- whether a segment may affect a customer, for example who gets an offer
- whether to run `make promote`
