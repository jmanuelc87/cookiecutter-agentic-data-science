- Don't open, print, describe or upload real images, texts or recordings without explicit user approval.
  Work with the manifest, the reports and synthetic samples.
- Don't download a pretrained model or dataset without explicit user approval.
- Never remove duplicates or problem files without showing the report first.
- Compare every deep learning result with the simple baseline.
- Reports, tracking and documentation contain sample IDs and numbers. They don't contain images, text or
  audio from real data by default. `examples_in_local_reports` in the brief may allow examples in
  `reports/examples` on this machine. They are never uploaded{% if cookiecutter.tracking == "wandb" %} to W&B{% endif %}, committed to Git{% if cookiecutter.docs == "mkdocs" %} or added to the MkDocs
  site{% else %} or published{% endif %}.
