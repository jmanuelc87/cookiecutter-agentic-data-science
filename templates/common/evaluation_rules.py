Indices = tuple[np.ndarray, np.ndarray]


class LeakageError(ValueError):
    """Training data contains information that belongs to the evaluation data."""


@dataclass(frozen=True)
class Metric:
    """What a metric means and which direction is good.

    Attributes:
        higher_is_better: Whether larger values are better.
        explanation: One plain sentence for people who read the results.
    """

    higher_is_better: bool
    explanation: str


@dataclass(frozen=True)
class FittedModel:
    """A fitted pipeline with everything needed to use it.

    Attributes:
        pipeline: Fitted preprocessing and model.
        settings: Other values learned from the training data, saved with the model as JSON.
    """

    pipeline: Pipeline
    settings: dict[str, Any]


Fit = Callable[[pd.DataFrame], Pipeline]
Scores = dict[str, float | None]
