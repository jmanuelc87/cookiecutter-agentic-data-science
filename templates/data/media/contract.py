{% set files = cookiecutter.data_type != "text" %}
class SampleError(ValueError):
    """A sample cannot be used. The message never contains its content."""

    def __init__(self, kind: str) -> None:
        """Remember the reason.

        Args:
            kind: One word for the report, such as `empty`.
        """
        super().__init__(f"the sample is {kind.replace('_', ' ')}")
        self.kind = kind


@dataclass(frozen=True)
class Inspection:
    """What `make data` learns about one sample.

    Attributes:
        sha256: Hash of the content, equal only for identical samples.
        fingerprint: Compared by `find_similar`. Empty if there is nothing to compare.
        description: Values of `NUMBERS`, used to analyze errors.
        warnings: Things that a person should look at.
    """

    sha256: str
    fingerprint: str
    description: dict[str, float]
    warnings: list[str]


@dataclass(frozen=True)
class Traits:
    """What a synthetic sample shows. Each task uses the traits that it needs.

    Attributes:
        position: Number of the sample.
        label: Which of two classes it belongs to, or None if that does not matter.
        amount: Something that can be measured, from 0 to 1.
{% if cookiecutter.task == "anomaly_detection" %}
        unusual: Whether it differs from all others.
{% endif %}
        kind: Which of four natural groups it belongs to, or None if there are none.
    """

    position: int
    label: bool | None = None
    amount: float = 0.5
{% if cookiecutter.task == "anomaly_detection" %}
    unusual: bool = False
{% endif %}
    kind: int | None = None


{% if files %}
# The fingerprints of near-duplicates differ in at most this share of their bits.
DIFFERENT_SHARE = {{ "0.06" if cookiecutter.data_type == "image" else "0.25" }}


def find_similar(fingerprints: pd.Series, others: pd.Series) -> np.ndarray:
    """Find samples that are almost the same as one of the others.

    Args:
        fingerprints: Fingerprints of some samples.
        others: Fingerprints that they are compared with.

    Returns:
        For each of the first samples, how many of the others are similar.
    """
    length = int(max(fingerprints.str.len().max(), others.str.len().max()))

    def bits(values: pd.Series) -> np.ndarray:
        rows = [list(bytes.fromhex(value.ljust(length, "0"))) for value in values.fillna("")]
        table = np.array(rows, dtype=np.uint8).reshape(len(rows), length // 2)
        return np.unpackbits(table, axis=1).astype(np.int32)

    first, second = bits(fingerprints), bits(others)
    usable, limit = second.any(axis=1), DIFFERENT_SHARE * first.shape[1]
    counts = np.zeros(len(first), dtype=int)
    for start in range(0, len(first), 1000):
        rows = first[start : start + 1000]
        equal_ones = rows @ second.T
        different = rows.sum(axis=1)[:, None] + second.sum(axis=1)[None, :] - 2 * equal_ones
        counts[start : start + 1000] = ((different <= limit) & usable).sum(axis=1)
    return np.where(first.any(axis=1), counts, 0)
{% else %}
def find_similar(fingerprints: pd.Series, others: pd.Series) -> np.ndarray:
    """Find samples that are almost the same as one of the others.

    Args:
        fingerprints: Fingerprints of some samples.
        others: Fingerprints that they are compared with.

    Returns:
        For each of the first samples, how many of the others are similar.
    """
    counts = others[others.fillna("") != ""].value_counts()
    return np.asarray(fingerprints.map(counts).fillna(0), dtype=int)
{% endif %}


def content_column(frame: pd.DataFrame) -> str:
    """Find the column that holds or locates the samples.

    Args:
        frame: Manifest rows.

    Returns:
        `text` or `path`.
    """
    return "text" if "text" in frame else "path"


def description_columns(frame: pd.DataFrame) -> list[str]:
    """List the columns that describe a sample without showing it.

    Args:
        frame: Rows written by `make data`.

    Returns:
        Columns that the error analysis uses.
    """
    return [name for name in (*NUMBERS, *SEGMENTS) if name in frame]


class SelectContent(TransformerMixin, BaseEstimator):
    """Pass on only the column with the samples, so that no model sees an ID or the answer."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:  # noqa: N803
        """Do nothing except to remember the number of columns.

        Args:
            X: Manifest rows.
            y: Not used.

        Returns:
            The fitted transformer.
        """
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        """Select the column.

        Args:
            X: Manifest rows.

        Returns:
            One row and one column for each sample: a {{ "full path" if files else "text" }}.
        """
        return X[[content_column(X)]].to_numpy(dtype=object)
{% if files %}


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
{% endif %}
