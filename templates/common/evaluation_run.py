def run(paths: Paths) -> None:
    """Score the trained model and the baselines on the test set.

    Args:
        paths: Project paths.
    """
    # Imported here because these modules use the rules defined above.
    from . import plots, tracking
{% if cookiecutter.data_type != "tabular" %}
    from .dataset import read_rows
{% endif %}
    from .modeling.model import fit_estimator, load_model

    brief = load_brief(paths)
    config = load_evaluation_config(paths)
    training = read_json(paths.training_record)
{% if cookiecutter.data_type == "tabular" %}
    train, test = pd.read_csv(paths.train), pd.read_csv(paths.test)
{% else %}
    train, test = read_rows(paths.train, paths), read_rows(paths.test, paths)
{% endif %}
    check_no_leakage(train, test, brief)

    model = load_model(paths.model).model
    metrics = {"model": score_model(model, test, brief, config)}
{% if cookiecutter.task == "clustering" and cookiecutter.framework == "pytorch" %}
    selected = Pipeline(model.pipeline.steps[1:])
{% else %}
    selected = model.pipeline.named_steps["model"]
{% endif %}
    for name, estimator in baseline_estimators(selected, brief).items():
        fit = partial(fit_estimator, estimator, brief=brief)
        baseline = finish_model(fit, train, brief, config)
        metrics[name] = score_model(baseline, test, brief, config)

    metric = brief.primary_metric
    score = metrics["model"][metric]
    files = plots.make_figures(model, test, brief, paths.figures)
    write_json(paths.error_analysis, plots.error_analysis(model, test, brief))
    files.append(paths.error_analysis)
{% if cookiecutter.task == "anomaly_detection" %}
    # Contains row IDs, so it stays in data/ and is never sent to the tracker.
    plots.write_review_list(model, test, brief, paths.review_list)
{% elif cookiecutter.task == "clustering" %}
    files.append(plots.write_group_profiles(model, paths.group_profiles))
{% endif %}
{% if cookiecutter.data_type != "tabular" %}
    # Real samples stay on this machine: `files` never includes them.
    plots.write_examples(model, test, brief, paths.examples)
{% endif %}

    with tracking.start_run(
        paths, brief, job="evaluate", parent_run_id=training["tracking"]["run_id"]
    ) as tracker:
        tracker.log_metrics(
            {
                f"test_{name}" if owner == "model" else f"{owner}_test_{name}": value
                for owner, values in metrics.items()
                for name, value in values.items()
                if value is not None
            }
        )
        tracker.log_files(files)
        evaluation_run_id = tracker.run_id

    write_json(paths.metrics, metrics)
    record = {
        **training,
        "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metrics": {"cross_validation": training["metrics"], "test": metrics},
        "result": {
            "primary_metric": metric,
            "score": score,
            "minimum_score": brief.minimum_score,
            "meets_minimum": meets_minimum(brief, score),
{% if cookiecutter.task == "anomaly_detection" %}
            # Without labels nothing shows which scores are right, so there is no winner.
            "beats_baselines": all(
                is_better(metric, score, values[metric])
                for name, values in metrics.items()
                if name != "model"
            )
            if brief.label_column
            else None,
{% elif cookiecutter.task == "clustering" and cookiecutter.framework == "pytorch" %}
            # The simple baseline compares samples in other units, so its score is only shown.
            "beats_baselines": is_better(metric, score, metrics["baseline_shuffled"][metric]),
{% else %}
            "beats_baselines": all(
                is_better(metric, score, values[metric])
                for name, values in metrics.items()
                if name != "model"
            ),
{% endif %}
{% if cookiecutter.task in ["anomaly_detection", "clustering"] %}
            "reviewer": brief.reviewer,
{% endif %}
{% if cookiecutter.task == "clustering" %}
            "evidence_of_groups": evidence_of_groups(metrics, config),
{% endif %}
        },
        "metric_explanations": {name: METRICS[name].explanation for name in metrics["model"]},
        "tracking": {**training["tracking"], "evaluation_run_id": evaluation_run_id},
    }
    record["config"] = {
        "training": load_training_config(paths).model_dump(),
        "evaluation": config.model_dump(),
        "brief": brief.model_dump(),
    }
    write_json(paths.run_record, record)
    logger.info(
        "test %s: %s (minimum %s)",
        metric,
        "undefined" if score is None else f"{score:.4f}",
        brief.minimum_score,
    )


if __name__ == "__main__":
{% if cookiecutter.task in ["classification", "regression"] %}
    setup_logging()
    run(Paths())
{% else %}
    # Python loads this file twice: as `__main__` and when other modules import it. Run the imported
    # copy, so that every module sees the same classes.
    from {{ cookiecutter.__module_name }}.evaluation import run as run_step

    setup_logging()
    run_step(Paths())
{% endif %}
