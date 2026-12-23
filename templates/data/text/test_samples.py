def test_cleaning_keeps_accents_case_numbers_and_emoji(training_config: TrainingConfig) -> None:
    settings = training_config.preprocessing.model_validate({})
    assert samples.clean("  ¡Qué  bien,\nJosé! 😀 3,5 ", settings) == "¡Qué bien, José! 😀 3,5"
    # The same letter can be stored in two ways.
    assert samples.clean("cafe\u0301", settings) == "café"


def test_long_texts_are_cut_off_and_reported(training_config: TrainingConfig) -> None:
    settings = training_config.preprocessing.model_copy(update={"maximum_characters": 10})
    assert samples.clean("á" * 50, settings) == "á" * 10
    assert samples.inspect("á" * 50, settings).warnings == ["cut_off"]
    assert samples.inspect("á" * 10, settings).warnings == []
    with pytest.raises(samples.SampleError, match="empty"):
        samples.inspect(" \n", settings)


def test_near_duplicates_have_the_same_words(training_config: TrainingConfig) -> None:
    settings = training_config.preprocessing
    first, second, other = (
        samples.inspect(text, settings)
        for text in ("El café está frío.", "el cafe esta FRIO!!", "El café está caliente.")
    )
    assert first.fingerprint == second.fingerprint != other.fingerprint
    assert first.sha256 != second.sha256


def test_other_encodings_are_reported(tmp_path: Path) -> None:
    file = tmp_path / "text"
    file.write_bytes("año".encode("latin-1"))
    with pytest.raises(samples.SampleError, match="not utf 8"):
        samples.read_text(str(file))
    file.write_bytes("\ufeffaño".encode())
    assert samples.read_text(str(file)) == "año"


def test_words_accents_and_emoji_are_features() -> None:
    texts = np.array([["¡Qué día! 😀"], ["Que dia"], ["¡Qué día! 😀"], ["Que dia"]], dtype=object)
    vocabulary = set(samples.simple_features(reduced=False).fit(texts)[-1].vocabulary_)
    assert vocabulary == {"¡", "Qué", "día", "!", "😀", "Que", "dia"}
