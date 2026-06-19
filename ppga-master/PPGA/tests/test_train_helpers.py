"""Tests for helper functions in train.py that can be tested in isolation."""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _squash_info(info):
    """Copy of _squash_info from train.py for isolated testing."""
    info = [i for i in info if i]
    new_info = {}
    keys = set([k for i in info for k in i.keys()])
    keys.discard("TimeLimit.truncated")
    for key in keys:
        mean = np.mean([np.array(d[key]).sum() for d in info if key in d])
        new_info[key] = mean
    return new_info


class TestSquashInfo:
    def test_empty_info_list(self):
        result = _squash_info([])
        assert result == {}

    def test_single_info(self):
        result = _squash_info([{"episode_reward": 5.0}])
        assert result["episode_reward"] == 5.0

    def test_multiple_infos_mean(self):
        infos = [
            {"episode_reward": 10.0},
            {"episode_reward": 20.0},
            {"episode_reward": 30.0},
        ]
        result = _squash_info(infos)
        assert np.isclose(result["episode_reward"], 20.0)

    def test_discards_time_limit_key(self):
        infos = [
            {"episode_reward": 5.0, "TimeLimit.truncated": True},
        ]
        result = _squash_info(infos)
        assert "TimeLimit.truncated" not in result
        assert "episode_reward" in result

    def test_filters_empty_infos(self):
        infos = [{}, {"episode_reward": 10.0}, {}, {"episode_reward": 20.0}]
        result = _squash_info(infos)
        assert np.isclose(result["episode_reward"], 15.0)

    def test_array_rewards(self):
        infos = [
            {"episode_reward": np.array([1.0, 2.0])},
            {"episode_reward": np.array([3.0, 4.0])},
        ]
        result = _squash_info(infos)
        # sum of [1,2] = 3, sum of [3,4] = 7, mean = 5
        assert np.isclose(result["episode_reward"], 5.0)

    def test_multiple_keys(self):
        infos = [
            {"episode_reward": 10.0, "episode_length": 100},
            {"episode_reward": 20.0, "episode_length": 200},
        ]
        result = _squash_info(infos)
        assert np.isclose(result["episode_reward"], 15.0)
        assert np.isclose(result["episode_length"], 150.0)

    def test_missing_keys_in_some_infos(self):
        infos = [
            {"episode_reward": 10.0, "special_metric": 5.0},
            {"episode_reward": 20.0},
        ]
        result = _squash_info(infos)
        assert np.isclose(result["episode_reward"], 15.0)
        # special_metric only in first info, mean is just 5.0
        assert np.isclose(result["special_metric"], 5.0)
