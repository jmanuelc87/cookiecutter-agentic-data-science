def fetch_model(settings: dict[str, Any], confirm: Callable[[str], bool]) -> Path | None:
    """Show a model and download it if a person agrees.

    Args:
        settings: Fields of `PretrainedConfig`.
        confirm: Shows a text and asks for permission.

    Returns:
        The local folder, or None if the person did not agree.
    """
    model_id, revision = settings["model_id"], settings["revision"]
    if not model_id or not revision:
        raise ValueError(
            "set model.pretrained.model_id and model.pretrained.revision in configs/training.yaml"
        )
    folder = model_folder(settings)
    if (folder / SOURCE).exists():
        print(f"{model_id} is already on this machine: {folder}")
        return folder
    info = HfApi().model_info(model_id, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise ValueError(f"{revision} is not a commit of {model_id}")
    files = [file for file in info.siblings or [] if _is_wanted(file.rfilename)]
    if not any(file.rfilename.endswith(".safetensors") for file in files):
        raise ValueError(f"{model_id} has no safetensors files at this commit, so it is not used")
    card = info.card_data.to_dict() if info.card_data else {}
    name = card.get("license_name") or card.get("license") or "unknown"
    size = sum(file.size or 0 for file in files)
    question = (
        f"Model:   {model_id}\nCommit:  {revision}\nSize:    {size / 1e6:.0f} MB\n"
        f"License: {name}\nPage:    https://huggingface.co/{model_id}/tree/{revision}\n"
        "Read the license and the model card first."
    )
    if not confirm(question):
        return None
    snapshot_download(
        model_id,
        revision=revision,
        local_dir=folder,
        allow_patterns=[file.rfilename for file in files],
    )
    write_json(
        folder / SOURCE,
        {"model_id": model_id, "revision": revision, "license": name, "size": size},
    )
    return folder


def _is_wanted(name: str) -> bool:
{% if cookiecutter.__r2r_pair == "T2I" %}
    # Every part of the model has its own folder.
    return name.count("/") < 2 and any(Path(name).match(pattern) for pattern in WANTED)
{% else %}
    return "/" not in name and any(Path(name).match(pattern) for pattern in WANTED)
{% endif %}


def _ask_person(question: str) -> bool:
    print(question)
    if not sys.stdin.isatty():
        raise RuntimeError("a download needs a person: run `make fetch-model` in a terminal")
    return input("Download it? Type yes: ").strip().lower() == "yes"


def main() -> int:
    """Download the model named in `configs/training.yaml`.

    Returns:
        Process exit code.
    """
    settings = load_training_config(Paths()).model.pretrained.model_dump()
    try:
        folder = fetch_model(settings, _ask_person)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("Nothing was downloaded." if folder is None else f"The model is in {folder}")
    return 0 if folder else 1


if __name__ == "__main__":
    raise SystemExit(main())
