{% set task = cookiecutter.task %}
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

{% if task != "forecasting" %}
from {{ cookiecutter.__module_name }}.evaluation import holdout_indices
{% endif %}
from {{ cookiecutter.__module_name }}.modeling import network

{% if task == "forecasting" %}
{% include "tasks/forecasting/test_network.py" %}
{% else %}
{% include "common/test_network_tabular.py" %}
{% endif %}


{% include "common/test_network_device.py" %}
