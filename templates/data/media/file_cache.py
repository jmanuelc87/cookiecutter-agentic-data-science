def read_content(value: str) -> bytes:
    """Read a file.

    Args:
        value: Full path.

    Returns:
        Its content.
    """
    path = Path(value)
    if not path.is_file():
        raise SampleError("missing")
    content = path.read_bytes()
    if not content:
        raise SampleError("empty")
    return content


def cached(
    content: bytes, settings: dict[str, Any], compute: Callable[[], np.ndarray]
) -> np.ndarray:
    """Reuse an earlier result for the same content and the same settings.

    Args:
        content: Content of the file.
        settings: Everything else that the result depends on.
        compute: Calculates the result if it is not in the cache.

    Returns:
        The stored or new result.
    """
    text = json.dumps({"version": CACHE_VERSION, **settings}, sort_keys=True)
    folder = config.CACHE_FOLDER / hashlib.sha256(text.encode()).hexdigest()[:16]
    file = folder / f"{hashlib.sha256(content).hexdigest()}.npy"
    if file.exists():
        return np.asarray(np.load(file, allow_pickle=False))
    result = compute()
    folder.mkdir(parents=True, exist_ok=True)
    # Renaming is atomic, so other processes never see half a file.
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as stream:
        np.save(stream, result, allow_pickle=False)
    Path(stream.name).replace(file)
    return result
