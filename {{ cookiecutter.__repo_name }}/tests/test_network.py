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


def test_device_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert network.choose_device().type == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert network.choose_device().type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert network.choose_device().type == "cpu"
    with pytest.raises(RuntimeError, match="not available"):
        network.choose_device("cuda")


def test_gpu_check_explains_missing_cuda(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert network.gpu_check() == 1
    assert "driver" in capsys.readouterr().err
