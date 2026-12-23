{% set pretrained = cookiecutter.__r2r_pair in ["T2T", "I2T", "A2T", "T2I"] %}
{% set text_output = cookiecutter.output_resource == "text" %}
"""Train the model and keep the checkpoint with the best generated outputs."""

import logging
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from .. import tracking
from ..brief import Brief, load_brief
from ..config import (
    Paths,
    TrainingConfig,
    load_evaluation_config,
    load_training_config,
    setup_logging,
    write_json,
)
from ..dataset import hash_data, read_rows
from ..evaluation import (
    METRICS,
    TASK,
    Samples,
    average_scores,
    choose_samples,
    score_outputs,
    selection_metric,
)
from ..resources import PAIR
from .model import R2RModel, Score
{% if pretrained %}
from .pretrained import PretrainedNetwork
{% endif %}

logger = logging.getLogger(__name__)


{% include "common/git_state.py" %}


def make_score(samples: Samples, brief: Brief, config: TrainingConfig) -> Score:
    """Create the function that compares checkpoints.

    Args:
        samples: Validation inputs and their right outputs.
        brief: Project brief.
        config: Training settings.

    Returns:
        A function that generates outputs and scores them. Higher is always better.
    """
    metric = selection_metric(brief)
    sign = 1 if METRICS[metric].higher_is_better else -1

    def score(generate: Any) -> float:
        outputs = generate(samples.inputs)
        table = score_outputs(outputs, samples, brief, config.preprocessing)
        return sign * average_scores(table{% if text_output %}, outputs, samples{% endif %})[metric]

    return score


def run(paths: Paths) -> None:
    """Train the model. This step never reads the test set.

    Args:
        paths: Project paths.
    """
    brief, config = load_brief(paths), load_training_config(paths)
{% if cookiecutter.__r2r_pair in ["I2I", "A2A"] %}
    if config.model.aligned_pairs != brief.pairs_aligned:
        raise ValueError(
            "model.aligned_pairs in configs/training.yaml and pairs_aligned in project_brief.yaml "
            "must agree"
        )
{% endif %}
    train, validation = read_rows(paths.train, paths), read_rows(paths.validation, paths)
    samples = choose_samples(
        validation,
        config.preprocessing,
        number=config.training.validation_samples,
        seed=load_evaluation_config(paths).split_seed,
    )

    with tracking.start_run(paths, brief, job="train") as tracker:
        model = R2RModel(config)
        trainable, total = model.count_parameters()
        model.fit(train, make_score(samples, brief, config))
        metric, compared = brief.primary_metric, selection_metric(brief)
        origin = git_state(paths.root)
        raw_path = config.data.raw_path
        raw_hash = hash_data(paths.root / raw_path)
        model.save(
            paths.model,
            {"pair": PAIR, "run_id": tracker.run_id, "git_commit": origin["commit"]},
        )
        # The sign is removed again, so the number means the same as in the test results.
        score = model.best["score"] * (1 if METRICS[compared].higher_is_better else -1)
{% if pretrained %}
        base = model.network.describe() if isinstance(model.network, PretrainedNetwork) else None
        name = "pretrained" if base else "scratch"
{% else %}
        name = "scratch"
{% endif %}
        tracker.log_params(
            {
                "task": TASK,
                "pair": PAIR,
                "primary_metric": metric,
                "higher_is_better": METRICS[metric].higher_is_better,
                "seed": config.seed,
                "selected_model": name,
                "parameters": trainable,
                "split_strategy": brief.split.strategy,
                "data_sha256": raw_hash,
                "git_commit": origin["commit"] or "none",
                "learning_rate": config.training.learning_rate,
                "steps": config.training.steps,
                "batch_size": config.training.batch_size,
            }
        )
        tracker.log_metrics({f"validation_{compared}": score, "best_step": model.best["step"]})
        model_version = (
            tracker.register_candidate(paths.model) if config.register_candidate else None
        )

        write_json(
            paths.training_record,
            {
                "schema_version": 2,
                "task": TASK,
                "pair": PAIR,
                "primary_metric": metric,
                "higher_is_better": METRICS[metric].higher_is_better,
                "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "seed": config.seed,
                "selected_model": name,
                "parameters": {"trainable": trainable, "total": total},
                "data": {"raw_path": raw_path, "sha256": raw_hash, "training_pairs": len(train)},
                "git": origin,
                "device": model.trained_on,
{% if pretrained %}
                "pretrained_model": base,
{% endif %}
                "environment": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "torch": version("torch"),
{% if pretrained %}
                    "transformers": version("transformers"),
{% endif %}
                },
                "metrics": {compared: score},
                "checkpoints": model.history,
                "tracking": {
                    "tool": tracking.TOOL,
                    "run_id": tracker.run_id,
                    "model_version": model_version,
                },
            },
        )


if __name__ == "__main__":
    setup_logging()
    run(Paths())
