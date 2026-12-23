{% set files = cookiecutter.data_type != "text" %}
def test_features_do_not_depend_on_other_rows(frame: pd.DataFrame, brief: Brief) -> None:
    expected = features.build_features(frame).head(10)
    pd.testing.assert_frame_equal(features.build_features(frame.head(10)), expected)
    assert features.feature_columns(frame, brief) == [samples.content_column(frame)]


def test_demo_data_never_replaces_other_data(tmp_path: Path) -> None:
    paths = Paths(tmp_path)
    shutil.copy(Paths().brief, paths.brief)
    file = tmp_path / "data" / "raw" / "files" / "holiday.jpg"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"real")
    with pytest.raises(dataset.SchemaError, match="nothing was written"):
        dataset.write_demo_data(paths)
    assert file.read_bytes() == b"real"


def test_ids_and_texts_are_never_read_as_numbers_or_missing_values(tmp_path: Path) -> None:
    file = tmp_path / "manifest.csv"
    file.write_text("sample_id,text\n001,NA\n002,1.50\n", encoding="utf-8")
    frame = dataset.read_raw(file)
    assert frame["sample_id"].tolist() == ["001", "002"]
    assert frame["text"].tolist() == ["NA", "1.50"]


@pytest.mark.parametrize(
    "path", ["", "/etc/hosts", "../secret", "a/../../secret", "C:\\secret", "link/secret"]
)
def test_paths_that_lead_outside_the_folder_are_rejected(path: str, tmp_path: Path) -> None:
    folder = tmp_path / "files"
    folder.mkdir()
    (folder / "link").symlink_to(tmp_path)
    frame = pd.DataFrame({"sample_id": ["a", "b"], "path": ["sub/fine", path]})
    with pytest.raises(dataset.SchemaError, match="lead outside"):
        dataset.resolve_paths(frame, folder)
    assert dataset.resolve_paths(frame.head(1), folder)["path"].item() == str(folder / "sub/fine")


def test_report_names_every_problem_and_changes_nothing(
    tmp_path: Path, training_config: TrainingConfig
) -> None:
{% if files %}
    good, other = (
        samples.make_sample(samples.Traits(i, amount=i / 2), np.random.default_rng(i))
        for i in range(2)
    )
    contents = {"good": good, "copy": good, "empty": b"", "broken": b"no sample", "other": other}
{% else %}
    # Texts can also be in files instead of the manifest.
    contents = {
        "good": "Un café, por favor.".encode(),
        "copy": "Un café, por favor.".encode(),
        "empty": b"  ",
        "broken": "Un café".encode("latin-1"),
        "other": b"Tea with milk.",
    }
{% endif %}
    folder = tmp_path / "files"
    folder.mkdir()
    for name, content in contents.items():
        (folder / name).write_bytes(content)
    listed = ["good", "copy", "empty", "broken", "missing"]
    frame = pd.DataFrame({"sample_id": listed, "path": [str(folder / name) for name in listed]})
    rows, report = dataset.inspect_samples(frame, training_config.preprocessing, folder)
    problems = {kind: entry["sample_ids"] for kind, entry in report["problems"].items()}
    assert problems == {
        "empty": ["empty"],
        "missing": ["missing"],
        "{{ "unreadable" if files else "not_utf_8" }}": ["broken"],
    }
    assert report["warnings"]["duplicate"] == {"count": 2, "sample_ids": ["good", "copy"]}
    assert report["unlisted_files"] == 1
    assert dataset.find_unlisted(frame, folder) == ["other"]
    assert rows["content_sha256"].notna().sum() == 2
    with pytest.raises(dataset.SchemaError, match="Nothing was deleted"):
        dataset.fail_on_problems(report, "")
    assert {file.name: file.read_bytes() for file in folder.iterdir()} == contents


def test_report_has_ids_and_numbers_only(finished_run: Paths) -> None:
    report = read_json(finished_run.data_report)
    assert report["samples"] == dataset.DEMO_ROWS
    assert report["problems"] == {} and report["unlisted_files"] == 0
    assert "duplicate" not in report["warnings"]
    text = json.dumps(report)
{% if files %}
    assert samples.SUFFIX not in text and str(finished_run.root) not in text
{% else %}
    assert not [value for value in dataset.make_synthetic_data()["text"] if value in text]
{% endif %}


def test_hash_covers_the_manifest_and_every_file(tmp_path: Path) -> None:
    manifest, folder = tmp_path / "manifest.csv", tmp_path / "files"
    folder.mkdir()
    manifest.write_text("a", encoding="utf-8")
    (folder / "one").write_bytes(b"1")
    hashes = [dataset.hash_data(manifest)]
    for file, content in ((folder / "one", b"2"), (folder / "two", b"1"), (manifest, b"b")):
        file.write_bytes(content)
        hashes.append(dataset.hash_data(manifest))
    (folder / "two").rename(folder / "three")
    hashes.append(dataset.hash_data(manifest))
    assert len(set(hashes)) == len(hashes)
{% if files %}


def test_cache_depends_on_content_and_settings(tmp_path: Path) -> None:
    calls = []

    def compute() -> np.ndarray:
        calls.append(1)
        return np.ones(2)

    for content, setting in ((b"a", 1), (b"a", 1), (b"b", 1), (b"a", 2)):
        assert samples.cached(content, {"test": setting}, compute).tolist() == [1, 1]
    assert len(calls) == 3
{% endif %}
