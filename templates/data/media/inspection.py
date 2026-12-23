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
