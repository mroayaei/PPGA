import torch
import pytest

from storage import RolloutStorage, _flatten_helper


class MockObsSpace:
    def __init__(self, shape):
        self.shape = shape


class _DiscreteMeta(type):
    @property
    def __name__(cls):
        return "Discrete"


class MockDiscreteActionSpace(metaclass=_DiscreteMeta):
    def __init__(self, n):
        self.n = n


class _BoxMeta(type):
    @property
    def __name__(cls):
        return "Box"


class MockContinuousActionSpace(metaclass=_BoxMeta):
    def __init__(self, shape):
        self.shape = shape


class TestFlattenHelper:
    def test_basic_flatten(self):
        tensor = torch.randn(4, 3, 5)
        result = _flatten_helper(4, 3, tensor)
        assert result.shape == (12, 5)

    def test_flatten_preserves_values(self):
        tensor = torch.arange(24).float().view(4, 3, 2)
        result = _flatten_helper(4, 3, tensor)
        assert result.shape == (12, 2)
        assert torch.equal(result[0], tensor[0, 0])
        assert torch.equal(result[1], tensor[0, 1])

    def test_flatten_higher_dims(self):
        tensor = torch.randn(5, 2, 3, 4)
        result = _flatten_helper(5, 2, tensor)
        assert result.shape == (10, 3, 4)


class TestRolloutStorage:
    def setup_method(self):
        self.obs_space = MockObsSpace(shape=(10,))
        self.action_space = MockDiscreteActionSpace(n=4)
        self.num_steps = 5
        self.num_processes = 3
        self.recurrent_hidden_state_size = 1

    def _make_storage(self):
        return RolloutStorage(
            self.obs_space,
            self.action_space,
            self.recurrent_hidden_state_size,
            self.num_steps,
            self.num_processes,
        )

    def test_init_shapes_discrete(self):
        storage = self._make_storage()
        assert storage.obs.shape == (6, 3, 10)  # num_steps+1
        assert storage.rewards.shape == (5, 3, 1)
        assert storage.actions.shape == (5, 3, 1)
        assert storage.actions.dtype == torch.long
        assert storage.masks.shape == (6, 3, 1)
        assert storage.value_preds.shape == (6, 3, 1)
        assert storage.returns.shape == (6, 3, 1)
        assert storage.action_log_probs.shape == (5, 3, 1)
        assert storage.bad_masks.shape == (6, 3, 1)
        assert storage.recurrent_hidden_states.shape == (6, 3, 1)

    def test_init_shapes_continuous(self):
        action_space = MockContinuousActionSpace(shape=(2,))
        storage = RolloutStorage(
            self.obs_space,
            action_space,
            self.recurrent_hidden_state_size,
            self.num_steps,
            self.num_processes,
        )
        assert storage.actions.shape == (5, 3, 2)
        assert storage.actions.dtype == torch.float32

    def test_insert_increments_step(self):
        storage = self._make_storage()
        assert storage.step == 0
        obs = torch.randn(3, 10)
        rhs = torch.zeros(3, 1)
        actions = torch.randint(0, 4, (3, 1))
        action_log_probs = torch.randn(3, 1)
        value_preds = torch.randn(3, 1)
        rewards = torch.randn(3, 1)
        masks = torch.ones(3, 1)
        bad_masks = torch.ones(3, 1)

        storage.insert(obs, rhs, actions, action_log_probs, value_preds, rewards, masks, bad_masks)
        assert storage.step == 1

    def test_insert_wraps_around(self):
        storage = self._make_storage()
        obs = torch.randn(3, 10)
        rhs = torch.zeros(3, 1)
        actions = torch.randint(0, 4, (3, 1))
        action_log_probs = torch.randn(3, 1)
        value_preds = torch.randn(3, 1)
        rewards = torch.randn(3, 1)
        masks = torch.ones(3, 1)
        bad_masks = torch.ones(3, 1)

        for _ in range(self.num_steps):
            storage.insert(obs, rhs, actions, action_log_probs, value_preds, rewards, masks, bad_masks)
        assert storage.step == 0  # wraps around

    def test_insert_stores_data(self):
        storage = self._make_storage()
        obs = torch.ones(3, 10) * 5.0
        rhs = torch.zeros(3, 1)
        actions = torch.ones(3, 1, dtype=torch.long) * 2
        action_log_probs = torch.ones(3, 1) * -0.5
        value_preds = torch.ones(3, 1) * 1.5
        rewards = torch.ones(3, 1) * 0.7
        masks = torch.zeros(3, 1)
        bad_masks = torch.zeros(3, 1)

        storage.insert(obs, rhs, actions, action_log_probs, value_preds, rewards, masks, bad_masks)

        assert torch.equal(storage.obs[1], obs)
        assert torch.equal(storage.actions[0], actions)
        assert torch.equal(storage.rewards[0], rewards)
        assert torch.equal(storage.masks[1], masks)
        assert torch.equal(storage.bad_masks[1], bad_masks)

    def test_after_update(self):
        storage = self._make_storage()
        # Fill with some data
        final_obs = torch.randn(3, 10)
        storage.obs[-1] = final_obs
        final_masks = torch.zeros(3, 1)
        storage.masks[-1] = final_masks

        storage.after_update()

        assert torch.equal(storage.obs[0], final_obs)
        assert torch.equal(storage.masks[0], final_masks)

    def test_to_device(self):
        storage = self._make_storage()
        storage.to("cpu")  # Should work without error
        assert storage.obs.device == torch.device("cpu")

    def test_compute_returns_no_gae(self):
        storage = self._make_storage()
        # Fill with simple data
        for i in range(self.num_steps):
            storage.rewards[i] = torch.ones(3, 1)
            storage.masks[i + 1] = torch.ones(3, 1)
            storage.bad_masks[i + 1] = torch.ones(3, 1)
            storage.value_preds[i] = torch.zeros(3, 1)

        next_value = torch.zeros(3, 1)
        gamma = 0.99
        storage.compute_returns(next_value, use_gae=False, gamma=gamma, gae_lambda=0.95)

        # Returns should be computed via discounted sum
        # With all rewards=1, masks=1, no time limits, returns should be geometric sum
        assert storage.returns.shape == (6, 3, 1)
        # Last return should be next_value (0)
        # returns[4] = reward[4] + gamma * returns[5] = 1 + 0.99 * 0 = 1
        assert torch.allclose(storage.returns[4], torch.ones(3, 1), atol=1e-5)

    def test_compute_returns_with_gae(self):
        storage = self._make_storage()
        for i in range(self.num_steps):
            storage.rewards[i] = torch.ones(3, 1)
            storage.masks[i + 1] = torch.ones(3, 1)
            storage.bad_masks[i + 1] = torch.ones(3, 1)
            storage.value_preds[i] = torch.ones(3, 1) * 0.5

        next_value = torch.ones(3, 1) * 0.5
        gamma = 0.99
        gae_lambda = 0.95
        storage.compute_returns(next_value, use_gae=True, gamma=gamma, gae_lambda=gae_lambda)

        assert storage.returns.shape == (6, 3, 1)
        # With GAE, returns = advantages + value_preds
        # All should be positive since rewards are positive
        assert (storage.returns[:-1] > 0).all()

    def test_compute_returns_no_proper_time_limits(self):
        storage = self._make_storage()
        for i in range(self.num_steps):
            storage.rewards[i] = torch.ones(3, 1) * 2.0
            storage.masks[i + 1] = torch.ones(3, 1)
            storage.bad_masks[i + 1] = torch.ones(3, 1)
            storage.value_preds[i] = torch.zeros(3, 1)

        next_value = torch.zeros(3, 1)
        storage.compute_returns(
            next_value, use_gae=False, gamma=0.99, gae_lambda=0.95,
            use_proper_time_limits=False
        )
        # returns[-1] = 0, returns[4] = 2 + 0.99*0 = 2
        assert torch.allclose(storage.returns[4], torch.ones(3, 1) * 2.0, atol=1e-5)

    def test_compute_returns_gae_no_proper_time_limits(self):
        storage = self._make_storage()
        for i in range(self.num_steps):
            storage.rewards[i] = torch.ones(3, 1)
            storage.masks[i + 1] = torch.ones(3, 1)
            storage.bad_masks[i + 1] = torch.ones(3, 1)
            storage.value_preds[i] = torch.zeros(3, 1)

        next_value = torch.zeros(3, 1)
        storage.compute_returns(
            next_value, use_gae=True, gamma=0.99, gae_lambda=0.95,
            use_proper_time_limits=False
        )
        assert (storage.returns[:-1] > 0).all()

    def test_compute_returns_with_done_masks(self):
        storage = self._make_storage()
        for i in range(self.num_steps):
            storage.rewards[i] = torch.ones(3, 1)
            storage.masks[i + 1] = torch.ones(3, 1)
            storage.bad_masks[i + 1] = torch.ones(3, 1)
            storage.value_preds[i] = torch.zeros(3, 1)

        # Episode terminates at step 2
        storage.masks[3] = torch.zeros(3, 1)

        next_value = torch.zeros(3, 1)
        storage.compute_returns(next_value, use_gae=False, gamma=0.99, gae_lambda=0.95)

        # After done, returns should reset
        # returns[3] should not depend on returns[4] because mask[3] = 0
        # Actually mask[3]=0 means step 2's return doesn't use step 3's return
        # returns[2] = reward[2] + gamma * mask[3] * returns[3] = 1 + 0 = 1
        assert torch.allclose(storage.returns[2], torch.ones(3, 1), atol=1e-5)

    def test_feed_forward_generator(self):
        storage = self._make_storage()
        # Fill storage with data
        for i in range(self.num_steps):
            storage.obs[i] = torch.randn(3, 10)
            storage.actions[i] = torch.randint(0, 4, (3, 1))
            storage.action_log_probs[i] = torch.randn(3, 1)
            storage.value_preds[i] = torch.randn(3, 1)
            storage.returns[i] = torch.randn(3, 1)
            storage.masks[i] = torch.ones(3, 1)
        storage.obs[-1] = torch.randn(3, 10)

        advantages = storage.returns[:-1] - storage.value_preds[:-1]
        num_mini_batch = 3

        batches = list(storage.feed_forward_generator(advantages, num_mini_batch))
        assert len(batches) > 0

        for batch in batches:
            obs_batch, rhs_batch, actions_batch, vp_batch, ret_batch, masks_batch, old_alp_batch, adv_batch = batch
            assert obs_batch.shape[1] == 10
            assert actions_batch.shape[1] == 1

    def test_feed_forward_generator_with_mini_batch_size(self):
        storage = self._make_storage()
        for i in range(self.num_steps):
            storage.obs[i] = torch.randn(3, 10)
            storage.actions[i] = torch.randint(0, 4, (3, 1))
            storage.action_log_probs[i] = torch.randn(3, 1)
            storage.value_preds[i] = torch.randn(3, 1)
            storage.returns[i] = torch.randn(3, 1)
            storage.masks[i] = torch.ones(3, 1)

        advantages = storage.returns[:-1] - storage.value_preds[:-1]
        batches = list(storage.feed_forward_generator(advantages, mini_batch_size=5))
        assert len(batches) > 0
        for batch in batches:
            obs_batch = batch[0]
            assert obs_batch.shape[0] == 5

    def test_recurrent_generator(self):
        num_processes = 4
        obs_space = MockObsSpace(shape=(10,))
        storage = RolloutStorage(
            obs_space,
            self.action_space,
            recurrent_hidden_state_size=64,
            num_steps=self.num_steps,
            num_processes=num_processes,
        )
        for i in range(self.num_steps):
            storage.obs[i] = torch.randn(num_processes, 10)
            storage.actions[i] = torch.randint(0, 4, (num_processes, 1))
            storage.action_log_probs[i] = torch.randn(num_processes, 1)
            storage.value_preds[i] = torch.randn(num_processes, 1)
            storage.returns[i] = torch.randn(num_processes, 1)
            storage.masks[i] = torch.ones(num_processes, 1)
        storage.recurrent_hidden_states[0] = torch.randn(num_processes, 64)

        advantages = storage.returns[:-1] - storage.value_preds[:-1]
        num_mini_batch = 2

        batches = list(storage.recurrent_generator(advantages, num_mini_batch))
        assert len(batches) == 2

        for batch in batches:
            obs_batch, rhs_batch, actions_batch, vp_batch, ret_batch, masks_batch, old_alp_batch, adv_batch = batch
            # T * N samples where N = num_processes // num_mini_batch = 2
            assert obs_batch.shape == (self.num_steps * 2, 10)
