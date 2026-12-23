def summarize(scores: list[Scores]) -> dict[str, Scores]:
    """Combine the scores of all folds, leaving out folds where a metric is undefined.

    Args:
        scores: Metrics of each fold.

    Returns:
        Mean and standard deviation of every metric; None if no fold defines it.
    """
    table = pd.DataFrame(scores).astype(float)

    def number(value: float) -> float | None:
        return None if np.isnan(value) else float(value)

    return {
        str(name): {"mean": number(table[name].mean()), "std": number(table[name].std(ddof=0))}
        for name in table
    }


def is_better(metric: str, score: float | None, reference: float | None) -> bool:
    """Compare two scores of the same metric.

    Args:
        metric: Metric name.
        score: Score to judge. An undefined score is never better.
        reference: Score to compare with. Every defined score beats an undefined one.

    Returns:
        Whether `score` is strictly better.
    """
    if score is None or reference is None:
        return score is not None
    return score > reference if METRICS[metric].higher_is_better else score < reference


def choose_best(metric: str, scores: dict[str, dict[str, Scores]]) -> str:
    """Choose the candidate with the best mean cross-validation score.

    Args:
        metric: Name of the primary metric.
        scores: Results of `cross_validate` by candidate. The first one wins a tie.

    Returns:
        Name of the best candidate.
    """
    best = next(iter(scores))
    for name in scores:
        if is_better(metric, scores[name][metric]["mean"], scores[best][metric]["mean"]):
            best = name
    if scores[best][metric]["mean"] is None:
        raise ValueError(f"{metric} is undefined for every candidate, so none can be chosen")
    return best


{% if cookiecutter.task in ["anomaly_detection", "clustering"] %}
def meets_minimum(brief: Brief, score: float | None) -> bool | None:
    """Compare a score with the minimum acceptable score in the brief.

    Args:
        brief: Project brief.
        score: Value of the primary metric.

    Returns:
        Whether the score is acceptable, or None if only a person decides.
    """
    if brief.minimum_score is None:
        return None
{% else %}
def meets_minimum(brief: Brief, score: float | None) -> bool:
    """Compare a score with the minimum acceptable score in the brief.

    Args:
        brief: Project brief.
        score: Value of the primary metric.

    Returns:
        Whether the score is acceptable.
    """
{% endif %}
    return score == brief.minimum_score or is_better(
        brief.primary_metric, score, brief.minimum_score
    )
