class SchemaError(ValueError):
    """The data does not match the expected schema."""


@dataclass(frozen=True)
class Column:
    """Expected properties of one raw column.

    Attributes:
        kind: `number` for numeric columns, `text` for everything else.
        nullable: Whether missing values are allowed.
        minimum: Smallest allowed number.
        maximum: Largest allowed number.
        allowed: Complete set of allowed values.
    """

    kind: Literal["number", "text"]
    nullable: bool = False
    minimum: float | None = None
    maximum: float | None = None
    allowed: tuple[str | int, ...] | None = None
