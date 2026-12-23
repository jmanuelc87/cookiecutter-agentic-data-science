# Contributing

Report problems and ideas in the
[issues on GitHub](https://github.com/jmanuelc87/cookiecutter-agentic-data-science/issues). For a larger change, open
an issue first, so that nobody works on something that does not fit.

## Set up

You need the same tools as for [using the template](index.md#quickstart).

```bash
git clone https://github.com/jmanuelc87/cookiecutter-agentic-data-science.git
cd cookiecutter-agentic-data-science
uv sync
```

| Path | Content |
|---|---|
| `cookiecutter.json` | the options and their questions |
| `answers.schema.json` | the rules for each option |
| `scripts/generate.py` | checks the answers and generates a project |
| `hooks/` | checks before, and cleaning after, the generation |
| `{{ cookiecutter.__repo_name }}/` | the files of the generated projects |
| `templates/` | code of each task and of each data type, and code that they share |
| `examples/` | example answers, and the cases on this site |
| `docs/` | this site |

## Run the tests

```bash
uv run scripts/run_tests.py --suite fast
uv run ruff check .
uv run ruff format --check .
```

These fast tests generate a project for each of the 25 valid combinations of data type, task and framework, and for each of
the nine `r2r` pairs, but do not install them. One test needs the internet, to look up PyTorch versions.

The focused tests install a project to check one feature, without training a model:

```bash
uv run scripts/run_tests.py --suite focused
```

The eight full tests, one for each task and three for `r2r`, install a project, train its default model and run every command.
They download several gigabytes the first time. Run them one at a time, because they compete for the processor. `--project` is
part of the name of a project, as in `.github/workflows/ci.yml`:

```bash
uv run scripts/run_tests.py --suite full --project r2r-pytorch-text-image
```

This runs a single test: `uv run scripts/run_tests.py --test tests/test_template.py::test_versions_match`.

The script saves the complete output and `result.json` in `.test-logs/<run_id>/`. The result has the failed tests with their
first error, the scores with their targets, and the tested commit. Coding agents run tests through the subagent in
`.claude/agents/test-runner.md`, which returns only a summary.

No other combination is trained by the tests. This runs the same full test for any of them:

```bash
uv run scripts/full_test.py --data-type text --task classification --framework pytorch
uv run scripts/full_test.py --task r2r --framework pytorch --input-resource text --output-resource audio
```

GitHub runs the fast and focused tests for every change, and the full tests on `main` and on demand. Do not weaken or skip a test
to make it pass.

## Add an option

1. Add the variable to `cookiecutter.json`, with the default first and its text in `__prompts__`.
2. Add the same values and default to `answers.schema.json`, and to `examples/answers.json`.
3. Use the option in the project files with `{% if %}` blocks. A tag alone on a line leaves no
   blank line. List files that only this option needs in `hooks/post_gen_project.py`.
4. In `tests/helpers.py`, add it to `rotated` and to the projects in `FULL` and `R2R_FULL`. In
   `tests/test_generated.py`, add its files, and the words that must not appear without it.
5. Describe it in `AGENTS.md`, in `docs/all-options.md`, and in the project's `AGENTS.md`, `README.md` and docs.
6. Increase `_template_version` in `cookiecutter.json` and `version` in `pyproject.toml`.
7. Run `make site` and commit `docs/generated/`. Then run the fast and full tests.

To add a value to an existing option, follow the same steps.

### Add a task

`train.py`, `predict.py`, `tracking.py`, the Make commands and the pipeline steps are the same for every
task; a test compares them. The differences are in `templates/tasks/<task>/`, and code that several tasks
share is in `templates/common/`. The project files include these fragments, so generated code reads as if
it was written for one task. `r2r` has its own versions of these files, because its models use `fit` and `generate`; see
"Change the r2r task".

1. Add the value as in "Add an option". The other tasks are the examples to copy from.
2. Create `templates/tasks/<task>/` with the files below. Every module offers the same functions:

   | File | Content |
   |---|---|
   | `dataset.py`, `synthetic.py`, `data_problems.py` | `SCHEMA`, `make_synthetic_data`, `validate_schema` |
   | `features.py` | `build_features`, `feature_columns`, `build_preprocessor` |
   | `evaluation.py` | `TASK`, `METRICS` with direction and explanation, `split_frame`, `fold_frames`, `finish_model`, `score_model`, `baseline_estimators` |
   | `model.py`, `candidates.yaml`, `network.py` | `candidate_models`, `build_estimator`, `fit_estimator`, `predict_rows` with the output columns |
   | `plots.py` | `make_figures`, `error_analysis` |
   | `brief.yaml`, `brief_types.py`, `brief_fields.py`, `brief_checks.py` | the facts that a person must give, and their checks |
   | `test_*.py` | tests of the brief, guardrails, metrics and output columns |
   | `rules.md`, `data_dictionary.md`, `model_card_*.md` | documentation |

   `finish_model` learns everything else that the model needs, such as a threshold, from training rows
   only. It returns a `FittedModel`, whose settings are saved with the model.
3. The synthetic data needs a known pattern. The model must beat its baseline clearly for any seed.
4. Look for conditions on `cookiecutter.task` in the project files, and extend them.
5. In `tests/test_full.py`, add the output columns, and deliberate mistakes that the guardrail tests must
   notice. Add an answers file to `examples/` and the project to `.github/workflows/ci.yml`.

### Add a data type

A data type is behind a second, smaller contract, so tasks do not know what a sample is, and data code does not know the
task. Its code is in `templates/data/<type>/`; `templates/data/media/` has what images, text and audio share.

1. Add the value as in "Add an option", and its valid combinations to `check_combination` in `scripts/generate.py`, to the
   pre-generation hook and to `is_valid` in `tests/helpers.py`.
2. Create `templates/data/<type>/` with the files below:

   | File | Content |
   |---|---|
   | `samples.py` | `read_content`, `inspect` (check and describe), `load` or `clean` (prepare), `simple_features` for the baseline, `make_sample` (synthetic), `write_example` |
   | `config.py`, `training.yaml` | `PreprocessingConfig` and its defaults |
   | `test_samples.py` | unusual inputs, such as empty, damaged or very large samples |

3. Add its layers to `templates/data/media/encoder.py`: `augment`, `Inputs` (batches), `SampleEncoder` and `SampleDecoder`.
4. The synthetic samples need a category, a number, unusual samples and groups, so that they work for every task.
5. Give estimators rows of the manifest, never loaded files. Splits then work as for tables.

### Change the r2r task

Everything is in `templates/tasks/r2r/`. There is one encoder for each input and one decoder for each output. Encoders don't
know the output, and decoders don't know the input. The pair only decides the metrics, the demo and the pretrained model.

| File | Content |
|---|---|
| `text.py`, `image.py`, `audio.py` | the same functions for each resource: check, load, turn into numbers and back, compare, write |
| `synthetic.py` | the 12 concepts in every resource, and the reader that recognizes them |
| `encoder.py`, `decoder.py`, `network.py` | the network that is trained from scratch |
| `pretrained.py` | the four pairs with a pretrained model |
| `model.py` | `fit` with checkpoints, `generate`, `save` and `load` |
| `evaluation.py`, `review.py` | splits, metrics, baselines, the wrong-input and copying checks, the human review |

The full tests need a reader score of at least 70% for I2A and A2T and 50% for T2I, and less than 25% with wrong inputs.
If a change misses a target, improve the model. Do not lower the target.

### Add a license

1. Download the official text, unchanged, to the `licenses/` folder of the project files, as `<value>.txt`. Add its
   address, pinned to a version if possible, the date and the checksum to `sources.json`.
2. Add the value to `license` and its prompt in `cookiecutter.json`, and to `answers.schema.json`. Add its name to
   `__license_name`, and its SPDX identifier, or a `LicenseRef-` one, to `__license_id`.
3. The post-generation hook replaces lines that start with `Copyright (c) `. Check that this is right for the new
   text.
4. If the project's README needs more information, as for Apache 2.0, add it there with an `if` block.
5. In `tests/helpers.py`, add it to `LICENSES`, and adapt the rotation. In `tests/test_generated.py`, add the words
   that must not appear without it.
6. Describe it in `AGENTS.md` and `docs/all-options.md`, increase the version, run `make site` and run all tests.

## Change the PyTorch version

`_torch_version`, `_torchvision_version`, `_torchaudio_version` and `_cuda_index` in `cookiecutter.json` belong together:
each torchvision and torchaudio version works with certain PyTorch versions only. Change them together, then run the tests. One of
them checks that the lockfile works for every platform and Python version.

## Change this site

```bash
make site
make site-serve
```

`make site` creates `docs/generated/`, builds the site and checks its links. `make site-serve` shows it at the
address it prints.

- Do not edit files in `docs/generated/`. `scripts/build_docs.py` creates them from the options and from projects that
  it really generates. Commit them together with your change; a test fails if they are out of date.
- The examples are stored in `examples/<name>/`, and the pages include them. Change them there.
- Use only standard Markdown extensions, no plugins.

## Commit messages

Use [conventional commits](https://www.conventionalcommits.org/) with fewer than 250 characters, such as
`fix: reject an empty project name`. The types are `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore` and
`perf`.
