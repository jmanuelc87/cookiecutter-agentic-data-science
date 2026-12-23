# Agentic Data Science Template

This [Cookiecutter](https://cookiecutter.readthedocs.io/) template creates a machine learning
project that already runs on synthetic data, with written instructions for the AI agent, or person, who
adapts it to real data.

## Quickstart

You need:

- [Git](https://git-scm.com/)
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs Python
- Make
- macOS with Apple Silicon, or Linux x86_64. Windows and Intel Macs are not supported.

=== "AI agent (recommended)"

    Clone the template:

    ```bash
    git clone https://github.com/jmanuelc87/cookiecutter-agentic-data-science.git
    cd cookiecutter-agentic-data-science
    ```

    Open this folder in a coding agent that reads `AGENTS.md` or `CLAUDE.md`, and paste a request:

    ```{ .text .wrap }
    --8<-- "examples/customer-churn/request.md"
    ```

    The agent chooses the options, checks them, creates the project next to the template and tells you
    where it is.

=== "Command line"

    Clone the template and copy the example answers:

    ```bash
    git clone https://github.com/jmanuelc87/cookiecutter-agentic-data-science.git
    cd cookiecutter-agentic-data-science
    cp examples/customer-churn/answers.json ../answers.json
    ```

    Edit `../answers.json` if you like. [All options](all-options.md) explains each value. Then check the
    answers and generate the project:

    ```bash
    uv run scripts/generate.py --answers ../answers.json --dry-run --output-dir ..
    uv run scripts/generate.py --answers ../answers.json --output-dir ..
    ```

=== "Interactive"

    Answer the questions one by one. The project is created in the current folder:

    ```bash
    uvx cookiecutter gh:jmanuelc87/cookiecutter-agentic-data-science
    ```

    This uses Cookiecutter directly, so it skips part of what `scripts/generate.py` does:

    - It checks the project name, the copyright holder and the year, but not the other text answers. For
      example, it runs template syntax such as `{{ ... }}` in a description instead of rejecting it.
    - If you pass options on the command line, it ignores misspelled names.
    - It does not write `.template-answers.json`, the record of your options.

## Run the new project

```bash
cd ../customer-churn
make setup
make check
make pipeline
```

If you used the interactive way, go to the folder that was just created instead.

- `make setup` installs the dependencies. It needs the internet.
- `make check` checks the style and the types, and runs the tests.
- `make pipeline` checks the data, builds the features, and trains and evaluates a model.

All three work before you add any data, because a new project contains a small synthetic dataset. No
account or server is needed.

## Example

This is what the command line prints for the first example, a customer churn project:

```console
--8<-- "generated/output/customer-churn.txt"
```

The path depends on where you cloned the template.

## Next steps

- See five complete cases, from the first request to the project brief, in [Examples](examples/index.md).
- Read the design rules, and the reason for each, in [Opinions](opinions.md).
- Work with [images, text or audio](data-types/index.md).
- Turn one text, image or sound into another with [Resource to resource](r2r/index.md).
- Go from a new project to a finished model with [Using the template](using-the-template.md).

## Directory structure

These are the files of the customer churn example. Some depend on the [options](all-options.md) you
choose.

```text
--8<-- "generated/trees/customer-churn.txt"
```

## Credits

The structure of the projects, and of this site, follows
[Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) by DrivenData. This
project is not affiliated with it.
