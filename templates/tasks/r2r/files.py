{% set files = [cookiecutter.input_resource, cookiecutter.output_resource] != ["text", "text"] %}
"""What {{ "all kinds of samples" if files else "both sides" }} share: errors, descriptions and near-duplicates{% if files %}, files and the cache{% endif %}."""

{% if files %}
import hashlib
import json
import tempfile
from collections.abc import Callable
{% endif %}
from dataclasses import dataclass
{% if files %}
from pathlib import Path
from typing import Any
{% endif %}

import numpy as np
{% if files %}
import pandas as pd

from . import config

# Increase this number when the code that prepares samples changes.
CACHE_VERSION = 1
# Share of the comparisons in two fingerprints that may differ between near-duplicates.
DIFFERENT_SHARE = 0.05
# Written into every generated file, so that it can be recognized later.
MARK = "synthetic: true"
{% endif %}

# A text, the colors of an image by channel, row and column, or a sound by time.
Content = str | np.ndarray


{% include "data/media/inspection.py" %}
{% if files %}


{% include "data/media/near_duplicates.py" %}


{% include "data/media/file_cache.py" %}
{% endif %}
