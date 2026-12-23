{% set files = cookiecutter.data_type != "text" %}
{% include "data/media/inspection.py" %}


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


{% include "data/media/near_duplicates.py" %}
{% else %}
{% include "data/media/near_duplicates_text.py" %}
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


{% include "data/media/file_cache.py" %}
{% endif %}
