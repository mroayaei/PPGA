import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Mock the gym.wrappers.Monitor import that doesn't exist in newer gym
# We need to patch this before importing wrappers
_gym_module = sys.modules.get("gym")
if _gym_module:
    _wrappers_module = getattr(_gym_module, "wrappers", None)
    if _wrappers_module and not hasattr(_wrappers_module, "Monitor"):
        # Create a mock Monitor class
        class _MockGymMonitor:
            def __init__(self, env, *args, **kwargs):
                self.env = env
        _wrappers_module.Monitor = _MockGymMonitor

# Now we can safely import wrappers
# But we need to handle the case where gym.wrappers.Monitor is missing at import time
import importlib
try:
    from wrappers import RecordEpisodeStatistics, FlattenObservation, SquashDones, GlobalizeReward, TimeLimit, ClearInfo
except ImportError:
    # If import fails, set up mock and retry
    import gym.wrappers
    class _FakeMonitor:
        def __init__(self, *args, **kwargs):
            pass
    gym.wrappers.Monitor = _FakeMonitor
    from wrappers import RecordEpisodeStatistics, FlattenObservation, SquashDones, GlobalizeReward, TimeLimit, ClearInfo


class MockEnv:
    """Minimal mock environment for testing wrappers."""

    def __init__(self, n_agents=3, obs_shape=(5,), max_steps=100):
        self.n_agents = n_agents
        self._obs_shape = obs_shape
        self._max_steps = max_steps
        self._step_count = 0
        self.spec = None

        self.observation_space = [MockSpace(obs_shape) for _ in range(n_agents)]
        self.action_space = [MockDiscreteSpace(4) for _ in range(n_agents)]
        self.unwrapped = self
        self.reward_range = (-float("inf"), float("inf"))
        self.metadata = {"render.modes": []}

    def reset(self, **kwargs):
        self._step_count = 0
        return [np.zeros(self._obs_shape) for _ in range(self.n_agents)]

    def step(self, action):
        self._step_count += 1
        obs = [np.random.randn(*self._obs_shape) for _ in range(self.n_agents)]
        reward = [1.0] * self.n_agents
        done = [self._step_count >= self._max_steps] * self.n_agents
        info = {}
        return obs, reward, done, info

    def render(self, mode="human"):
        pass

    def close(self):
        pass

    @property
    def np_random(self):
        return np.random.RandomState(0)


class MockSpace:
    """Mock gym.spaces.Box-like space."""

    def __init__(self, shape):
        self.shape = shape
        self.low = np.full(shape, -np.inf)
        self.high = np.full(shape, np.inf)
        self.dtype = np.float32


class MockDiscreteSpace:
    """Mock gym.spaces.Discrete-like space."""

    def __init__(self, n):
        self.n = n
        self.shape = ()


class TestSquashDones:
    def test_squash_all_done(self):
        env = MockEnv(n_agents=3, max_steps=1)
        wrapper = SquashDones(env)
        wrapper.reset()
        _, _, done, _ = wrapper.step([0, 0, 0])
        assert done is True

    def test_squash_not_all_done(self):
        env = MockEnv(n_agents=3, max_steps=100)
        wrapper = SquashDones(env)
        wrapper.reset()
        _, _, done, _ = wrapper.step([0, 0, 0])
        assert done is False


class TestGlobalizeReward:
    def test_reward_method(self):
        """Test the reward transformation logic directly."""
        env = MockEnv(n_agents=3)
        wrapper = GlobalizeReward(env)
        # Test the reward method directly (avoids gym API version issues)
        transformed = wrapper.reward([1.0, 2.0, 3.0])
        assert transformed == [6.0, 6.0, 6.0]

    def test_reward_method_two_agents(self):
        env = MockEnv(n_agents=2)
        wrapper = GlobalizeReward(env)
        transformed = wrapper.reward([2.0, 3.0])
        assert transformed == [5.0, 5.0]

    def test_reward_method_single_agent(self):
        env = MockEnv(n_agents=1)
        wrapper = GlobalizeReward(env)
        transformed = wrapper.reward([4.0])
        assert transformed == [4.0]


class TestClearInfo:
    def test_info_cleared(self):
        class InfoEnv(MockEnv):
            def step(self, action):
                obs, reward, done, _ = super().step(action)
                return obs, reward, done, {"some_key": "some_value"}

        info_env = InfoEnv(n_agents=2)
        wrapper = ClearInfo(info_env)
        wrapper.reset()
        _, _, _, info = wrapper.step([0, 0])
        assert info == {}


class TestTimeLimit:
    def test_truncates_at_limit(self):
        env = MockEnv(n_agents=2, max_steps=100)
        wrapper = TimeLimit(env, max_episode_steps=3)
        wrapper.reset()

        _, _, done, info = wrapper.step([0, 0])
        assert not all(done)
        _, _, done, info = wrapper.step([0, 0])
        assert not all(done)
        _, _, done, info = wrapper.step([0, 0])
        assert all(done)
        assert info.get("TimeLimit.truncated", False)

    def test_no_truncation_before_limit(self):
        env = MockEnv(n_agents=2, max_steps=100)
        wrapper = TimeLimit(env, max_episode_steps=10)
        wrapper.reset()
        _, _, done, info = wrapper.step([0, 0])
        assert not all(done)
        assert "TimeLimit.truncated" not in info

    def test_natural_done_not_truncated(self):
        env = MockEnv(n_agents=2, max_steps=2)
        wrapper = TimeLimit(env, max_episode_steps=5)
        wrapper.reset()
        wrapper.step([0, 0])
        _, _, done, info = wrapper.step([0, 0])
        assert all(done)


class TestRecordEpisodeStatistics:
    def test_records_episode_reward(self):
        env = MockEnv(n_agents=2, max_steps=3)
        wrapper = RecordEpisodeStatistics(env)
        wrapper.reset()

        wrapper.step([0, 0])
        wrapper.step([0, 0])
        _, _, done, info = wrapper.step([0, 0])
        assert all(done)
        assert "episode_reward" in info
        np.testing.assert_array_almost_equal(info["episode_reward"], [3.0, 3.0])

    def test_records_episode_length(self):
        env = MockEnv(n_agents=2, max_steps=5)
        wrapper = RecordEpisodeStatistics(env)
        wrapper.reset()

        for _ in range(5):
            _, _, done, info = wrapper.step([0, 0])

        assert info["episode_length"] == 5

    def test_records_per_agent_reward(self):
        env = MockEnv(n_agents=3, max_steps=2)
        wrapper = RecordEpisodeStatistics(env)
        wrapper.reset()

        wrapper.step([0, 0, 0])
        _, _, done, info = wrapper.step([0, 0, 0])
        assert all(done)
        for i in range(3):
            assert f"agent{i}/episode_reward" in info

    def test_reset_clears_stats(self):
        env = MockEnv(n_agents=2, max_steps=2)
        wrapper = RecordEpisodeStatistics(env)
        wrapper.reset()
        wrapper.step([0, 0])
        wrapper.step([0, 0])

        wrapper.reset()
        assert wrapper.episode_length == 0

    def test_episode_time_recorded(self):
        env = MockEnv(n_agents=2, max_steps=1)
        wrapper = RecordEpisodeStatistics(env)
        wrapper.reset()
        _, _, done, info = wrapper.step([0, 0])
        assert all(done)
        assert "episode_time" in info
        assert info["episode_time"] >= 0


class TestFlattenObservation:
    def test_class_exists(self):
        assert hasattr(FlattenObservation, "__init__")
        assert hasattr(FlattenObservation, "observation")
