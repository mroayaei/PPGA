"""Tests for helper functions in run.py that can be tested in isolation."""

import os
import re
import tempfile
from pathlib import Path
from collections import defaultdict

import pytest


def _get_ingredient_from_mask(mask):
    """Copied from run.py for isolated testing."""
    if "/" in mask:
        return mask.split("/")
    return None, mask


def _filter_configs(configs, mask):
    """Copied from run.py for isolated testing."""
    ingredient, mask = _get_ingredient_from_mask(mask)
    regex = re.compile(mask)
    configs[ingredient] = list(filter(regex.search, configs[ingredient]))
    return configs


class TestGetIngredientFromMask:
    def test_no_ingredient(self):
        ingredient, mask = _get_ingredient_from_mask("rware*")
        assert ingredient is None
        assert mask == "rware*"

    def test_with_ingredient(self):
        result = _get_ingredient_from_mask("algorithm/rware*")
        assert result == ["algorithm", "rware*"]

    def test_plain_name(self):
        ingredient, mask = _get_ingredient_from_mask("config_name")
        assert ingredient is None
        assert mask == "config_name"


class TestFilterConfigs:
    def test_filter_no_ingredient(self):
        configs = defaultdict(list)
        configs[None] = ["rware-small", "rware-large", "lbf-small"]
        result = _filter_configs(configs, "rware.*")
        assert "rware-small" in result[None]
        assert "rware-large" in result[None]
        assert "lbf-small" not in result[None]

    def test_filter_with_ingredient(self):
        configs = defaultdict(list)
        configs["algorithm"] = ["fast", "slow", "faster"]
        result = _filter_configs(configs, "algorithm/fast")
        assert "fast" in result["algorithm"]
        assert "faster" in result["algorithm"]
        assert "slow" not in result["algorithm"]

    def test_filter_exact_match(self):
        configs = defaultdict(list)
        configs[None] = ["abc", "def", "ghi"]
        result = _filter_configs(configs, "^abc$")
        assert result[None] == ["abc"]

    def test_filter_no_matches(self):
        configs = defaultdict(list)
        configs[None] = ["abc", "def"]
        result = _filter_configs(configs, "xyz")
        assert result[None] == []

    def test_filter_all_match(self):
        configs = defaultdict(list)
        configs[None] = ["test1", "test2", "test3"]
        result = _filter_configs(configs, "test")
        assert len(result[None]) == 3
