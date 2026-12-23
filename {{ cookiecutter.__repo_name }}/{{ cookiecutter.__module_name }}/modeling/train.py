"""Select a model {{ "with cross-validation" if cookiecutter.data_type == "tabular" else "on the training data" }} and fit it on all training data."""

import logging
import platform
import subprocess
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

{% if cookiecutter.data_type == "tabular" %}
import pandas as pd

{% endif %}
from .. import tracking
from ..brief import load_brief
from ..config import (
    Paths,
    load_evaluation_config,
    load_training_config,
    setup_logging,
    write_json,
)
{% if cookiecutter.data_type == "tabular" %}
from ..dataset import hash_data
{% else %}
from ..dataset import hash_data, read_rows
{% endif %}
from ..evaluation import (
    METRICS,
    TASK,
    baseline_estimators,
    choose_best,
    cross_validate,
    finish_model,
)
from ..features import feature_columns
from .model import (
    ModelBundle,
    build_estimator,
    candidate_models,
    fit_candidate,
    fit_estimator,
    save_model,
    used_device,
)
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
from .pretrained import describe_model
{% endif %}

logger = logging.getLogger(__name__)


def git_state(root: Path) -> dict[str, Any]:
    """Describe the Git state, also without a repository or without commits.

    Args:
        root: Project folder.

    Returns:
        Commit hash or None, and whether there are uncommitted changes.
    """

    def git(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments], cwd=root, capture_output=True, text=True, check=False
            )
        except FileNotFoundError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    status = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "--verify", "--quiet", "HEAD"),
        "uncommitted_changes": None if status is None else bool(status),
    }


def run(paths: Paths) -> None:
    """Train the best candidate. This step never reads the test set.

    Args:
        paths: Project paths.
    """
    brief = load_brief(paths)
    config = load_training_config(paths)
    evaluation = load_evaluation_config(paths)
{% if cookiecutter.data_type == "tabular" %}
    frame = pd.read_csv(paths.train)
{% else %}
    frame = read_rows(paths.train, paths)
{% endif %}

    with tracking.start_run(paths, brief, job="train") as tracker:
        candidates = candidate_models(config, brief)
        fits = {
            name: partial(fit_candidate, candidate, config, brief)
            for name, candidate in candidates.items()
        }
        scores = {name: cross_validate(fit, frame, brief, evaluation) for name, fit in fits.items()}
        metric = brief.primary_metric
        best = choose_best(metric, scores)
        logger.info("selected %s: %s %.4f", best, metric, scores[best][metric]["mean"])
        selected = build_estimator(candidates[best], config)
        for name, estimator in baseline_estimators(selected, brief).items():
            fit_baseline = partial(fit_estimator, estimator, brief=brief)
            scores[name] = cross_validate(fit_baseline, frame, brief, evaluation)

        model = finish_model(fits[best], frame, brief, evaluation)
        origin = git_state(paths.root)
        metadata = {
            "model": candidates[best].model_dump(),
            "features": feature_columns(frame, brief),
{% if cookiecutter.data_type != "tabular" %}
            "preprocessing": config.preprocessing.model_dump(),
{% endif %}
            "run_id": tracker.run_id,
            "git_commit": origin["commit"],
        }
        save_model(ModelBundle(model, metadata), paths.model)

        raw_path = config.data.raw_path
        raw_hash = hash_data(paths.root / raw_path)
        direction = METRICS[metric].higher_is_better
        tracker.log_params(
            {
                "task": TASK,
                "primary_metric": metric,
                "higher_is_better": direction,
                "seed": config.seed,
                "selected_model": best,
                "split_strategy": brief.split.strategy,
                "data_sha256": raw_hash,
                "git_commit": origin["commit"] or "none",
                **{f"model.{key}": value for key, value in candidates[best].params.items()},
            }
        )
        tracker.log_metrics(
            {
                f"cv_{key}" if name == best else f"{name}_cv_{key}": value["mean"]
                for name, values in scores.items()
                for key, value in values.items()
                if value["mean"] is not None
            }
        )
        model_version = (
            tracker.register_candidate(paths.model) if config.register_candidate else None
        )

        write_json(
            paths.training_record,
            {
                "schema_version": 2,
                "task": TASK,
                "primary_metric": metric,
                "higher_is_better": direction,
                "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "seed": config.seed,
                "selected_model": best,
                "data": {"raw_path": raw_path, "sha256": raw_hash, "training_rows": len(frame)},
                "git": origin,
                "device": used_device(model.pipeline),
{% if cookiecutter.data_type != "tabular" and cookiecutter.framework == "pytorch" %}
                "pretrained_model": describe_model(config.model),
{% endif %}
                "environment": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "scikit-learn": version("scikit-learn"),
{% if cookiecutter.framework == "pytorch" %}
                    "torch": version("torch"),
{% if cookiecutter.data_type == "image" %}
                    "torchvision": version("torchvision"),
{% elif cookiecutter.data_type == "audio" %}
                    "torchaudio": version("torchaudio"),
{% endif %}
{% if cookiecutter.data_type != "tabular" %}
                    "transformers": version("transformers"),
{% endif %}
{% endif %}
                },
                "metrics": scores,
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
