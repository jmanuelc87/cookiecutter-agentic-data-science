FORMAT_VERSION = 2


@dataclass(frozen=True)
class ModelBundle:
    """A fitted model and where it comes from.

    Attributes:
        model: Fitted pipeline and its settings.
        metadata: Feature names, chosen candidate and origin of the model.
    """

    model: FittedModel
    metadata: dict[str, Any]
