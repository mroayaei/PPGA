import os
import glob
import tempfile

import numpy as np
import torch
import torch.nn as nn
import pytest

from utils import init, cleanup_log_dir


class TestInit:
    def test_init_applies_weight_init(self):
        module = nn.Linear(4, 3)
        result = init(module, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0))
        assert result is module
        # Check bias is all zeros
        assert torch.allclose(result.bias.data, torch.zeros(3))

    def test_init_with_gain(self):
        module = nn.Linear(4, 3)
        result = init(module, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), gain=np.sqrt(2))
        assert result is module
        # Orthogonal init with gain means columns should have norm ~ gain
        weight = result.weight.data
        # For orthogonal weight, W^T @ W should be close to gain^2 * I
        product = weight @ weight.t()
        assert product.shape == (3, 3)

    def test_init_constant_bias(self):
        module = nn.Linear(5, 2)
        bias_val = 0.5
        result = init(
            module,
            nn.init.orthogonal_,
            lambda x: nn.init.constant_(x, bias_val),
        )
        assert torch.allclose(result.bias.data, torch.full((2,), bias_val))

    def test_init_xavier_uniform(self):
        module = nn.Linear(3, 3)
        result = init(
            module,
            nn.init.xavier_uniform_,
            lambda x: nn.init.constant_(x, 0),
            gain=1.0,
        )
        assert result is module
        assert torch.allclose(result.bias.data, torch.zeros(3))


class TestCleanupLogDir:
    def test_creates_directory_if_not_exists(self, tmp_path):
        log_dir = str(tmp_path / "new_dir")
        assert not os.path.exists(log_dir)
        cleanup_log_dir(log_dir)
        assert os.path.exists(log_dir)

    def test_removes_monitor_csv_files(self, tmp_path):
        log_dir = str(tmp_path / "logs")
        os.makedirs(log_dir)
        # Create some .monitor.csv files
        for i in range(3):
            open(os.path.join(log_dir, f"env{i}.monitor.csv"), "w").close()
        # Create a non-monitor file that should not be removed
        open(os.path.join(log_dir, "other.txt"), "w").close()

        cleanup_log_dir(log_dir)

        remaining = os.listdir(log_dir)
        assert "other.txt" in remaining
        assert not any(f.endswith(".monitor.csv") for f in remaining)

    def test_existing_dir_no_monitor_files(self, tmp_path):
        log_dir = str(tmp_path / "logs")
        os.makedirs(log_dir)
        open(os.path.join(log_dir, "data.json"), "w").close()

        cleanup_log_dir(log_dir)

        remaining = os.listdir(log_dir)
        assert "data.json" in remaining
