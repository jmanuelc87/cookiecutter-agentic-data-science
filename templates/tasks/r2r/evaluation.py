{% set output = cookiecutter.output_resource %}
{% set pair = cookiecutter.__r2r_pair %}
{% set can_align = pair in ["I2I", "A2A"] %}
{% set same = cookiecutter.input_resource == output %}
{% set change = {"image": "pixel_distance", "audio": "logmel_distance"}.get(output, "") %}
"""PROTECTED: splits, leakage checks, metrics, baselines and the final evaluation.

Do not change this file without explicit approval from the project owner.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

{% if pair == "A2T" %}
import jiwer
{% endif %}
import numpy as np
import pandas as pd
{% if output == "text" %}
import sacrebleu
{% endif %}
from sklearn.neighbors import NearestNeighbors
{% if can_align and output == "image" %}
from torch import from_numpy
from torch.nn.functional import avg_pool2d
{% endif %}

from . import synthetic
from .brief import Brief, load_brief
from .config import (
    EvaluationConfig,
    Paths,
    PreprocessingConfig,
    load_evaluation_config,
    load_training_config,
    read_json,
    setup_logging,
    write_json,
)
from .dataset import CONCEPT, INPUT_ID, PAIR_ID, load_contents, read_rows
from .resources import PAIR, input_kind, output_kind

logger = logging.getLogger(__name__)

TASK = "r2r"
PARTS = ("train", "validation", "test")
Generate = Callable[[list[Any]], list[Any]]


@dataclass(frozen=True)
class Metric:
    """How to read a metric.

    Attributes:
        higher_is_better: Direction of the metric.
        explanation: One sentence for reports.
    """

    higher_is_better: bool
    explanation: str


METRICS = {
{% if output == "text" %}
    "chrf": Metric(True, "Overlap of letters and words with the right text, from 0 to 100."),
{% if pair == "A2T" %}
    "wer": Metric(False, "Wrong, missing and added words, divided by the words of the right text."),
    "cer": Metric(False, "The same as the word error rate, but for characters."),
{% endif %}
    "exact_match": Metric(True, "Share of outputs that are exactly the right text."),
{% else %}
{% if pair == "I2I" %}
    "mae": Metric(False, "Average difference to the right color, where 1 is black against white."),
    "psnr": Metric(True, "Difference to the right colors in decibels. Large errors count more."),
    "ssim": Metric(True, "Similarity of brightness, contrast and structure. 1 means identical."),
    "pixel_distance": Metric(False, "Average difference of colors. For information only."),
{% elif pair == "A2A" %}
    "si_sdr": Metric(
        True, "Similarity of the sound waves in decibels. Very low for estimated phases."
    ),
    "logmel_distance": Metric(False, "Average difference of the log-mel spectrograms in decibels."),
{% elif output == "image" %}
    "pixel_distance": Metric(
        False, "Average difference of colors. For information only: good outputs can differ."
    ),
{% else %}
    "logmel_distance": Metric(
        False, "Average difference of the spectrograms in decibels. For information only."
    ),
{% endif %}
    "match_rate": Metric(
        True,
        "Share of other right outputs that are further away than the right one. 0.5 is chance.",
    ),
    "human_review": Metric(True, "Average score of the human review, from 1 to 5."),
{% endif %}
    "concept_accuracy": Metric(
        True, "Demo only: share of outputs in which a simple reader recognizes the right concept."
    ),
}


class LeakageError(RuntimeError):
    """Training and evaluation data are not independent."""


def connected_groups(frame: pd.DataFrame, brief: Brief) -> pd.Series:
    """Number the pairs so that everything that must stay together has the same number.

    Pairs belong together if they have the same input, the same output or the same group, also
    through other pairs.

    Args:
        frame: Validated pairs.
        brief: Project brief.

    Returns:
        One number for each pair.
    """
    parent = list(range(len(frame)))

    def find(row: int) -> int:
        while parent[row] != row:
            parent[row] = parent[parent[row]]
            row = parent[row]
        return row

    for column in _shared_columns(brief):
        first: dict[Any, int] = {}
        for row, value in enumerate(frame[column]):
            parent[find(row)] = find(first.setdefault(value, row))
    return pd.Series([find(row) for row in range(len(frame))], index=frame.index)


def _shared_columns(brief: Brief) -> list[str]:
    columns = [INPUT_ID, "input_sha256", "output_sha256"]
    return [*columns, brief.group_column] if brief.group_column else columns


def split_frame(
    frame: pd.DataFrame, brief: Brief, config: EvaluationConfig
) -> dict[str, pd.DataFrame]:
    """Divide the pairs into training, validation and test data and check for leakage.

    Args:
        frame: Validated pairs.
        brief: Project brief.
        config: Evaluation settings.

    Returns:
        Rows by name of the part. With the strategy `time`, connected pairs from both sides of a
        limit are left out.
    """
    groups = connected_groups(frame, brief)
    sizes = {"test": config.test_size, "validation": config.validation_size}
    part = pd.Series("train", index=frame.index)
    if brief.split.strategy == "time":
        time = _time_values(frame[str(brief.split.column)])
        end = 1.0
        for name, size in sizes.items():
            newer = time > time.quantile(end - size)
            part[newer & (part == "train")] = name
            end -= size
        mixed = part.groupby(groups).transform("nunique") > 1
        if mixed.any():
            logger.warning("%d connected pairs span two periods and are left out", mixed.sum())
        part = part[~mixed]
    else:
        counts = groups.value_counts(sort=False)
        order = np.random.default_rng(config.split_seed).permutation(len(counts))
        # Every part ends with the group that reaches its size, so large groups can make it larger.
        filled = counts.iloc[order].cumsum().shift(fill_value=0) / len(frame)
        limit = 0.0
        for name, size in sizes.items():
            chosen = filled.index[(filled >= limit) & (filled < limit + size)]
            part[groups.isin(chosen)] = name
            limit += size
    parts = {name: frame.loc[part.index[part == name]] for name in PARTS}
    if empty := [name for name, rows in parts.items() if rows.empty]:
        raise LeakageError(
            f"no pairs are left for: {empty}. {groups.value_counts().max()} of {len(frame)} pairs "
            "are connected by the same input, output or group, and must stay together"
        )
    check_no_leakage(parts, brief)
    for name in ("validation", "test"):
        for side, kind in (("input", input_kind), ("output", output_kind)):
            column = f"{side}_fingerprint"
            if similar := int(
                (kind.find_similar(parts[name][column], parts["train"][column]) > 0).sum()
            ):
                logger.warning("%d %ss for %s are similar to training data", similar, side, name)
    return parts


def _time_values(values: pd.Series) -> pd.Series:
    return values if pd.api.types.is_numeric_dtype(values) else pd.to_datetime(values)


def check_no_leakage(parts: dict[str, pd.DataFrame], brief: Brief) -> None:
    """Fail if an input, an output, a group or newer data is in two parts.

    Args:
        parts: Rows by name of the part.
        brief: Project brief.
    """
    names = list(parts)
    for position, first in enumerate(names):
        for second in names[position + 1 :]:
            for column in (PAIR_ID, *_shared_columns(brief)):
                if shared := set(parts[first][column]) & set(parts[second][column]):
                    raise LeakageError(
                        f"{len(shared)} values of {column} are in {first} and {second}"
                    )
            if brief.split.strategy == "time":
                column = str(brief.split.column)
                older = _time_values(parts[first][column]).max()
                if older >= _time_values(parts[second][column]).min():
                    raise LeakageError(f"{first} data is not strictly older than {second} data")


@dataclass(frozen=True)
class Samples:
    """Inputs that are evaluated, with everything that is known about them.

    Attributes:
        ids: One `input_id` for each input.
        inputs: What the model receives.
        references: All right outputs of each input.
        concepts: What each synthetic input shows, or None for real data.
        rows: First manifest row of each input.
    """

    ids: list[str]
    inputs: list[Any]
    references: list[list[Any]]
    concepts: list[str] | None
    rows: pd.DataFrame


def choose_samples(
    frame: pd.DataFrame, limits: PreprocessingConfig, *, number: int, seed: int
) -> Samples:
    """Choose a fixed random sample of the inputs and read it.

    Args:
        frame: Pairs of one part.
        limits: Limits of both sides.
        number: Largest number of inputs.
        seed: Random seed.

    Returns:
        The inputs with all their outputs.
    """
    unique = sorted(set(frame[INPUT_ID]))
    order = np.random.default_rng(seed).permutation(len(unique))[:number]
    ids = [unique[position] for position in order]
    pairs = {name: rows for name, rows in frame.groupby(INPUT_ID) if name in set(ids)}
    first = pd.concat([pairs[name].head(1) for name in ids])
    return Samples(
        ids=ids,
        inputs=load_contents(first, "input", limits),
        references=[load_contents(pairs[name], "output", limits) for name in ids],
        concepts=[str(concept) for concept in first[CONCEPT]] if CONCEPT in frame else None,
        rows=first,
    )


def score_outputs(
    outputs: list[Any], samples: Samples, brief: Brief, limits: PreprocessingConfig
) -> pd.DataFrame:
    """Score every output on its own.

    Args:
        outputs: One output for each input.
        samples: The inputs and their right outputs. With several, the closest one counts.
        brief: Project brief.
        limits: Limits of both sides.

    Returns:
        One row for each output and one column for each metric.
    """
    table = pd.DataFrame(index=range(len(outputs)))
{% if output == "text" %}
    pairs = list(zip(outputs, samples.references, strict=True))
    table["chrf"] = [
        sacrebleu.sentence_chrf(text, [str(right) for right in rights]).score
        for text, rights in pairs
    ]
{% if pair == "A2T" %}
    table["wer"] = [
        min(_error_rate(jiwer.wer, text, right) for right in rights) for text, rights in pairs
    ]
    table["cer"] = [
        min(_error_rate(jiwer.cer, text, right) for right in rights) for text, rights in pairs
    ]
{% endif %}
    if not brief.several_good_outputs:
        table["exact_match"] = [float(text.strip() in rights) for text, rights in pairs]
{% else %}
{% if can_align %}
    if brief.pairs_aligned:
        for name, measure in ALIGNED.items():
            best = max if METRICS[name].higher_is_better else min
            table[name] = [
                best(measure(result, right, limits) for right in rights)
                for result, rights in zip(outputs, samples.references, strict=True)
            ]
{% endif %}
    vectors = output_kind.similarity_vectors(outputs, limits.output)
    distances = np.stack(
        [
            [abs(rows - vector).sum(axis=1).min() for vector in vectors]
            for rights in samples.references
            for rows in [output_kind.similarity_vectors(rights, limits.output)]
        ],
        axis=1,
    )
    own = distances.diagonal()
    table["{{ change }}"] = own
    others = max(1, len(outputs) - 1)
    closer = (distances > own[:, None]).sum(axis=1) + (distances == own[:, None]).sum(axis=1) / 2
    table["match_rate"] = (closer - 0.5) / others
{% endif %}
    if samples.concepts is not None:
        found = [synthetic.read_concept(result, limits) for result in outputs]
        table["concept_accuracy"] = [
            float(concept is not None and " ".join(concept) == right)
            for concept, right in zip(found, samples.concepts, strict=True)
        ]
    return table
{% if pair == "A2T" %}


def _error_rate(measure: Callable[..., Any], text: str, right: str) -> float:
    return float(measure(right, text)) if right.strip() else float(bool(text.strip()))
{% endif %}
{% if pair == "I2I" %}


def _mae(result: np.ndarray, right: np.ndarray, limits: PreprocessingConfig) -> float:
    return float(abs(result.astype(float) - right).mean() / 255)


def _psnr(result: np.ndarray, right: np.ndarray, limits: PreprocessingConfig) -> float:
    error = float(((result.astype(float) - right) ** 2).mean())
    # Identical images would be infinitely good, so the value has an upper limit.
    return min(100.0, 10 * float(np.log10(255**2 / max(error, 1e-9))))


def _ssim(result: np.ndarray, right: np.ndarray, limits: PreprocessingConfig) -> float:
    """Compare small windows of 7 x 7 colors, as described by Wang et al. (2004)."""
    first, second = (from_numpy(value.astype(np.float64))[None] for value in (result, right))

    def average(values: Any) -> Any:
        return avg_pool2d(values, 7, stride=1)

    mean_1, mean_2 = average(first), average(second)
    variance_1, variance_2 = average(first**2) - mean_1**2, average(second**2) - mean_2**2
    shared = average(first * second) - mean_1 * mean_2
    small_1, small_2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    above = (2 * mean_1 * mean_2 + small_1) * (2 * shared + small_2)
    below = (mean_1**2 + mean_2**2 + small_1) * (variance_1 + variance_2 + small_2)
    return float((above / below).mean())


ALIGNED = {"mae": _mae, "psnr": _psnr, "ssim": _ssim}
{% elif pair == "A2A" %}


def _logmel_distance(result: np.ndarray, right: np.ndarray, limits: PreprocessingConfig) -> float:
    first, second = output_kind.similarity_vectors([result, right], limits.output)
    return float(abs(first - second).sum())


def _si_sdr(result: np.ndarray, right: np.ndarray, limits: PreprocessingConfig) -> float:
    """Compare the sound waves after removing the difference in volume."""
    result, right = result.astype(float) - result.mean(), right.astype(float) - right.mean()
    expected = right * (result @ right) / max(float(right @ right), 1e-9)
    noise = result - expected
    return 10 * float(np.log10(max(expected @ expected, 1e-9) / max(noise @ noise, 1e-9)))


ALIGNED = {"logmel_distance": _logmel_distance, "si_sdr": _si_sdr}
{% endif %}


def average_scores(table: pd.DataFrame{% if output == "text" %}, outputs: list[Any], samples: Samples{% endif %}) -> dict[str, float]:
    """Combine the scores of all outputs.

    Args:
        table: Result of `score_outputs`.
{% if output == "text" %}
        outputs: The outputs that were scored.
        samples: The inputs and their right outputs.
{% endif %}

    Returns:
        One number for each metric.{% if output == "text" %} chrF{% if pair == "A2T" %} and the error rates are{% else %} is{% endif %} calculated over all texts together,
        as usual, so long texts count more.{% endif %}

    """
    scores = {str(name): float(table[name].mean()) for name in table}
{% if output == "text" %}
    # The right text that is closest to each output.
    closest = [
        max(
            (str(right) for right in rights),
            key=lambda right: sacrebleu.sentence_chrf(text, [right]).score,
        )
        for text, rights in zip(outputs, samples.references, strict=True)
    ]
    scores["chrf"] = float(sacrebleu.corpus_chrf(outputs, [closest]).score)
{% if pair == "A2T" %}
    if all(text.strip() for text in closest):
        scores["wer"] = float(jiwer.wer(closest, outputs))
        scores["cer"] = float(jiwer.cer(closest, outputs))
{% endif %}
{% endif %}
    return scores


def selection_metric(brief: Brief) -> str:
    """Name the metric that compares checkpoints and checks whether the input matters.

    Args:
        brief: Project brief.

    Returns:
        The primary metric{% if output != "text" %}, or `match_rate` if a person decides about the quality{% endif %}.
    """
{% if output == "text" %}
    return brief.primary_metric
{% else %}
    return "match_rate" if brief.primary_metric == "human_review" else brief.primary_metric
{% endif %}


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


class NearestInput:
    """Baseline without a model: return the output of the most similar training input."""

    def __init__(self, train: pd.DataFrame, limits: PreprocessingConfig) -> None:
        """Remember the training pairs.

        Args:
            train: Training pairs.
            limits: Limits of both sides.
        """
        self._train, self._limits = train.reset_index(drop=True), limits
        contents = load_contents(self._train, "input", limits)
        self._search = NearestNeighbors(
            n_neighbors=1, algorithm="brute", metric=input_kind.DISTANCE
        )
        self._search.fit(input_kind.similarity_vectors(contents, limits.input))

    def __call__(self, inputs: list[Any]) -> list[Any]:
        """Find an output for each input.

        Args:
            inputs: Inputs.

        Returns:
            Outputs of training pairs.
        """
        vectors = input_kind.similarity_vectors(inputs, self._limits.input)
        rows = self._search.kneighbors(vectors, return_distance=False)[:, 0]
        return load_contents(self._train.iloc[rows], "output", self._limits)


def make_baselines(train: pd.DataFrame, limits: PreprocessingConfig) -> dict[str, Generate]:
    """Create the simple methods that every result is compared with.

    Args:
        train: Training pairs.
        limits: Limits of both sides.

    Returns:
        Functions that turn inputs into outputs, by name.
    """
{% if same %}
    baselines: dict[str, Generate] = {"baseline_nearest_input": NearestInput(train, limits)}
    if limits.input == limits.output:
        baselines["baseline_unchanged_input"] = list
    return baselines
{% else %}
    return {"baseline_nearest_input": NearestInput(train, limits)}
{% endif %}


def wrong_input_check(right: pd.DataFrame, wrong: pd.DataFrame, metric: str) -> dict[str, Any]:
    """Tell whether the model uses its input.

    The model also received the input of another sample. If the outputs are then about as good as
    before, it ignores its input. The difference must be larger than twice its uncertainty.

    Args:
        right: Scores of outputs from the right inputs.
        wrong: Scores of outputs from the wrong inputs, compared with the same right outputs.
        metric: Metric to compare.

    Returns:
        Both scores and the answer.
    """
    gain = (right[metric] - wrong[metric]) * (1 if METRICS[metric].higher_is_better else -1)
    uncertainty = float(gain.std(ddof=1) / np.sqrt(len(gain))) if len(gain) > 1 else 0.0
    return {
        "metric": metric,
        "score_with_right_inputs": float(right[metric].mean()),
        "score_with_wrong_inputs": float(wrong[metric].mean()),
        "uncertainty": uncertainty,
        "uses_input": bool(gain.mean() > 2 * uncertainty and gain.mean() > 0),
    }


def copying_check(
    outputs: list[Any],
    ids: list[str],
    train: pd.DataFrame,
    limits: PreprocessingConfig,
    limit: float,
) -> dict[str, Any]:
    """Find outputs that are almost the same as an output in the training data.

    Args:
        outputs: Generated outputs.
        ids: Input ID of each output.
        train: Training pairs.
        limits: Limits of both sides.
        limit: Largest distance that counts as a copy.

    Returns:
        The number of copies and their IDs. A copy is not always wrong{% if output == "text" %}, for example for short texts{% endif %}.
    """
    known = output_kind.similarity_vectors(load_contents(train, "output", limits), limits.output)
    search = NearestNeighbors(n_neighbors=1, algorithm="brute", metric=output_kind.DISTANCE).fit(
        known
    )
    vectors = output_kind.similarity_vectors(outputs, limits.output)
    distances, rows = search.kneighbors(vectors)
    copies = [
        {
            INPUT_ID: name,
            f"training_{PAIR_ID}": str(train[PAIR_ID].iloc[row]),
            "distance": round(float(distance), 5),
        }
        for name, distance, row in zip(ids, distances[:, 0], rows[:, 0], strict=True)
        if distance <= limit
    ]
    return {
        "checked": len(outputs),
        "limit": limit,
        "median_distance": float(np.median(distances)),
        "copies": copies,
    }


def meets_minimum(brief: Brief, score: float | None) -> bool | None:
    """Compare a score with the minimum acceptable score in the brief.

    Args:
        brief: Project brief.
        score: Value of the primary metric, or None if a person must decide.

    Returns:
        Whether the score is acceptable, or None if it is not known yet.
    """
    if score is None:
        return None
    return score == brief.minimum_score or is_better(
        brief.primary_metric, score, brief.minimum_score
    )


def run(paths: Paths) -> None:
    """Generate outputs for a fixed sample of the test set and check them.

    Args:
        paths: Project paths.
    """
    # Imported here because these modules use the rules defined above.
    from . import plots, review, tracking
    from .modeling.model import R2RModel, choose_device

    brief, config = load_brief(paths), load_evaluation_config(paths)
    training, settings = read_json(paths.training_record), load_training_config(paths)
    parts = {name: read_rows(getattr(paths, name), paths) for name in PARTS}
    check_no_leakage(parts, brief)

    model = R2RModel.load(paths.model, choose_device(settings.device))
    limits, train = model.config.preprocessing, parts["train"]
    samples = choose_samples(parts["test"], limits, number=config.samples, seed=config.seed)
    logger.info("generating outputs for %d test inputs", len(samples.ids))
    outputs = {"model": model.generate(samples.inputs, seed=config.seed)}
    # Every input is replaced by the next one, so no sample keeps its own.
    shuffled = [*samples.inputs[1:], samples.inputs[0]]
    outputs["wrong_inputs"] = model.generate(shuffled, seed=config.seed)
    for name, baseline in make_baselines(train, limits).items():
        outputs[name] = baseline(samples.inputs)

    tables = {name: score_outputs(made, samples, brief, limits) for name, made in outputs.items()}
{% if output == "text" %}
    metrics = {
        name: average_scores(table, outputs[name], samples) for name, table in tables.items()
    }
{% else %}
    metrics = {name: average_scores(table) for name, table in tables.items()}
{% endif %}
    baselines = [name for name in outputs if name.startswith("baseline_")]
    metric, compared = brief.primary_metric, selection_metric(brief)
    score = metrics["model"].get(metric)
    checks = {
        "wrong_input": wrong_input_check(tables["model"], tables["wrong_inputs"], compared),
        "copying": copying_check(
            outputs["model"], samples.ids, train, limits, config.copying_limit
        ),
    }
    files = plots.make_figures(tables, compared, paths.figures)
    write_json(paths.error_analysis, plots.error_analysis(tables["model"], samples.rows, compared))
    files.append(paths.error_analysis)
    # Inputs and outputs stay on this machine: `files` never includes them.
    review.save_items(
        paths.evaluated,
        samples,
        outputs,
        limits,
        number=config.review_samples,
        run_id=training["tracking"]["run_id"],
    )

    with tracking.start_run(
        paths, brief, job="evaluate", parent_run_id=training["tracking"]["run_id"]
    ) as tracker:
        tracker.log_metrics(
            {
                f"test_{name}" if owner == "model" else f"{owner}_test_{name}": value
                for owner, values in metrics.items()
                for name, value in values.items()
            }
        )
        tracker.log_files(files)
        evaluation_run_id = tracker.run_id

    write_json(paths.metrics, metrics)
    record = {
        **training,
        "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metrics": {"validation": training["metrics"], "test": metrics},
        "result": {
            "primary_metric": metric,
            "score": score,
            "minimum_score": brief.minimum_score,
            "meets_minimum": meets_minimum(brief, score),
            "beats_baselines": all(
                is_better(compared, metrics["model"][compared], metrics[name][compared])
                for name in baselines
            ),
            "uses_input": checks["wrong_input"]["uses_input"],
            "copied_outputs": len(checks["copying"]["copies"]),
{% if output != "text" %}
            "human_review": "not done",
{% endif %}
        },
        "checks": checks,
        "evaluated_inputs": len(samples.ids),
        "metric_explanations": {name: METRICS[name].explanation for name in metrics["model"]},
        "tracking": {**training["tracking"], "evaluation_run_id": evaluation_run_id},
        "config": {
            "training": settings.model_dump(),
            "evaluation": config.model_dump(),
            "brief": brief.model_dump(),
        },
    }
    write_json(paths.run_record, record)
    wrong = checks["wrong_input"]
    logger.info(
        "%s test %s: %.4f, with wrong inputs %.4f",
        PAIR,
        compared,
        metrics["model"][compared],
        metrics["wrong_inputs"][compared],
    )
    if not wrong["uses_input"]:
        logger.warning(
            "THE MODEL SEEMS TO IGNORE ITS INPUT: wrong inputs give about the same %s", compared
        )
    if checks["copying"]["copies"]:
        logger.warning(
            "%d of %d outputs are almost identical to training outputs; see reports/run.json",
            len(checks["copying"]["copies"]),
            len(samples.ids),
        )


if __name__ == "__main__":
    setup_logging()
    run(Paths())
