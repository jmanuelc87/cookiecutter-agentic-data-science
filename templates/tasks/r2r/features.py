"""Divide the pairs into training, validation and test data."""

import logging

from .brief import load_brief
from .config import Paths, load_evaluation_config, setup_logging
from .dataset import read_rows, write_rows
from .evaluation import split_frame

logger = logging.getLogger(__name__)


def run(paths: Paths) -> None:
    """Split the validated pairs and save each part.

    Args:
        paths: Project paths.
    """
    brief = load_brief(paths)
    parts = split_frame(read_rows(paths.dataset, paths), brief, load_evaluation_config(paths))
    for name, file in (
        ("train", paths.train),
        ("validation", paths.validation),
        ("test", paths.test),
    ):
        write_rows(parts[name], file, paths)
        logger.info("%s: %d pairs", name, len(parts[name]))


if __name__ == "__main__":
    setup_logging()
    run(Paths())
