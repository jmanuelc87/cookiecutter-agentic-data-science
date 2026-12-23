# Text to image

This example creates a project that draws an image from a text (T2I). [Resource to resource](index.md) explains the model, the
data and the checks.

## Ask an agent

Clone the template and open it in your coding agent, as in the
[quickstart](../index.md#quickstart). Then paste this, with your own facts:

```{ .text .wrap }
Use this template to create a new project called "Icon Sketches".

Our designers write a short description of each icon before they draw it. We want a model that draws a first sketch from a new description. We have paired examples: each description belongs to one finished icon, and we may use both to train a model. So this is resource to resource, from text to image.

The icons are small and simple, so start with the model that is trained from scratch. Do not choose or download a pretrained model. Keep the experiment tracking on our own machine without an account. Version the data with DVC and include the documentation site. Do not grant a license.

Describe the project as "Draw a first sketch of an icon from its description." The author is "Data Science Team". The defaults are fine for everything else.

Generate the project, then tell me where it is and what you assumed. Do not start on the model yet.
```

## The answers

The agent turns the prompt into a file like this:

```json
--8<-- "examples/text-to-image.json"
```

## Other pairs

For another pair, change the example and "from text to image". Keep the sentence about paired examples: without them, this
template cannot train the model.
