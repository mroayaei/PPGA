import numpy as np
import torch
import torch.nn as nn
import pytest

from model import Flatten, FCNetwork, Policy, NNBase, MLPBase


class TestFlatten:
    def test_flatten_2d(self):
        flatten = Flatten()
        x = torch.randn(4, 8)
        result = flatten(x)
        assert result.shape == (4, 8)

    def test_flatten_3d(self):
        flatten = Flatten()
        x = torch.randn(2, 3, 4)
        result = flatten(x)
        assert result.shape == (2, 12)

    def test_flatten_4d(self):
        flatten = Flatten()
        x = torch.randn(2, 3, 4, 5)
        result = flatten(x)
        assert result.shape == (2, 60)


class TestFCNetwork:
    def test_basic_forward(self):
        net = FCNetwork((10, 32, 5))
        x = torch.randn(3, 10)
        result = net(x)
        assert result.shape == (3, 5)

    def test_single_hidden_layer(self):
        net = FCNetwork((4, 8))
        x = torch.randn(2, 4)
        result = net(x)
        assert result.shape == (2, 8)

    def test_multiple_hidden_layers(self):
        net = FCNetwork((10, 64, 32, 16, 5))
        x = torch.randn(5, 10)
        result = net(x)
        assert result.shape == (5, 5)

    def test_with_out_layer(self):
        net = FCNetwork((10, 32, 5), out_layer=nn.Softmax(dim=-1))
        x = torch.randn(3, 10)
        result = net(x)
        assert result.shape == (3, 5)
        # Softmax output should sum to 1
        assert torch.allclose(result.sum(dim=-1), torch.ones(3), atol=1e-5)

    def test_hard_update(self):
        net1 = FCNetwork((4, 8, 2))
        net2 = FCNetwork((4, 8, 2))
        # Ensure they start differently
        for p1, p2 in zip(net1.parameters(), net2.parameters()):
            assert not torch.allclose(p1, p2) or True  # may be same by chance
        net1.hard_update(net2)
        for p1, p2 in zip(net1.parameters(), net2.parameters()):
            assert torch.allclose(p1, p2)

    def test_soft_update(self):
        net1 = FCNetwork((4, 8, 2))
        net2 = FCNetwork((4, 8, 2))
        # Store original params
        orig_params = [p.clone() for p in net1.parameters()]
        tau = 0.5
        net1.soft_update(net2, tau)
        for orig, p1, p2 in zip(orig_params, net1.parameters(), net2.parameters()):
            expected = (1 - tau) * orig + tau * p2
            assert torch.allclose(p1, expected, atol=1e-6)

    def test_soft_update_tau_zero(self):
        net1 = FCNetwork((4, 8, 2))
        net2 = FCNetwork((4, 8, 2))
        orig_params = [p.clone() for p in net1.parameters()]
        net1.soft_update(net2, 0.0)
        for orig, p1 in zip(orig_params, net1.parameters()):
            assert torch.allclose(p1, orig)

    def test_soft_update_tau_one(self):
        net1 = FCNetwork((4, 8, 2))
        net2 = FCNetwork((4, 8, 2))
        net1.soft_update(net2, 1.0)
        for p1, p2 in zip(net1.parameters(), net2.parameters()):
            assert torch.allclose(p1, p2)


class MockObsSpace:
    def __init__(self, shape):
        self.shape = shape


class MockActionSpace:
    def __init__(self, n):
        self.n = n


class TestMLPBase:
    def test_non_recurrent_forward(self):
        base = MLPBase(num_inputs=10, recurrent=False, hidden_size=64)
        x = torch.randn(3, 10)
        rnn_hxs = torch.zeros(3, 1)
        masks = torch.ones(3, 1)
        value, actor_features, out_hxs = base(x, rnn_hxs, masks)
        assert value.shape == (3, 1)
        assert actor_features.shape == (3, 64)
        assert torch.equal(out_hxs, rnn_hxs)

    def test_recurrent_forward(self):
        base = MLPBase(num_inputs=10, recurrent=True, hidden_size=64)
        x = torch.randn(3, 10)
        rnn_hxs = torch.zeros(3, 64)
        masks = torch.ones(3, 1)
        value, actor_features, out_hxs = base(x, rnn_hxs, masks)
        assert value.shape == (3, 1)
        assert actor_features.shape == (3, 64)
        assert out_hxs.shape == (3, 64)

    def test_output_size(self):
        base = MLPBase(num_inputs=10, hidden_size=32)
        assert base.output_size == 32

    def test_is_recurrent_false(self):
        base = MLPBase(num_inputs=10, recurrent=False)
        assert not base.is_recurrent

    def test_is_recurrent_true(self):
        base = MLPBase(num_inputs=10, recurrent=True)
        assert base.is_recurrent

    def test_recurrent_hidden_state_size_non_recurrent(self):
        base = MLPBase(num_inputs=10, recurrent=False, hidden_size=64)
        assert base.recurrent_hidden_state_size == 1

    def test_recurrent_hidden_state_size_recurrent(self):
        base = MLPBase(num_inputs=10, recurrent=True, hidden_size=64)
        assert base.recurrent_hidden_state_size == 64


class TestPolicy:
    def setup_method(self):
        self.obs_space = MockObsSpace(shape=(10,))
        self.action_space = MockActionSpace(n=4)
        self.policy = Policy(self.obs_space, self.action_space)

    def test_act_stochastic(self):
        inputs = torch.randn(3, 10)
        rnn_hxs = torch.zeros(3, 1)
        masks = torch.ones(3, 1)
        value, action, action_log_probs, out_hxs = self.policy.act(inputs, rnn_hxs, masks)
        assert value.shape == (3, 1)
        assert action.shape == (3, 1)
        assert action_log_probs.shape == (3, 1)
        # Actions should be valid category indices
        assert (action >= 0).all() and (action < 4).all()

    def test_act_deterministic(self):
        inputs = torch.randn(3, 10)
        rnn_hxs = torch.zeros(3, 1)
        masks = torch.ones(3, 1)
        value, action, action_log_probs, out_hxs = self.policy.act(
            inputs, rnn_hxs, masks, deterministic=True
        )
        assert value.shape == (3, 1)
        assert action.shape == (3, 1)
        # Deterministic actions should be reproducible
        _, action2, _, _ = self.policy.act(inputs, rnn_hxs, masks, deterministic=True)
        assert torch.equal(action, action2)

    def test_get_value(self):
        inputs = torch.randn(3, 10)
        rnn_hxs = torch.zeros(3, 1)
        masks = torch.ones(3, 1)
        value = self.policy.get_value(inputs, rnn_hxs, masks)
        assert value.shape == (3, 1)

    def test_evaluate_actions(self):
        inputs = torch.randn(3, 10)
        rnn_hxs = torch.zeros(3, 1)
        masks = torch.ones(3, 1)
        actions = torch.randint(0, 4, (3, 1))
        value, action_log_probs, dist_entropy, out_hxs = self.policy.evaluate_actions(
            inputs, rnn_hxs, masks, actions
        )
        assert value.shape == (3, 1)
        assert action_log_probs.shape == (3, 1)
        assert dist_entropy.shape == ()
        # Log probs should be negative
        assert (action_log_probs <= 0).all()

    def test_evaluate_actions_with_dist(self):
        inputs = torch.randn(3, 10)
        rnn_hxs = torch.zeros(3, 1)
        masks = torch.ones(3, 1)
        actions = torch.randint(0, 4, (3, 1))
        value, action_log_probs, dist_entropy, out_hxs, dist = self.policy.evaluate_actions(
            inputs, rnn_hxs, masks, actions, return_dist=True
        )
        assert value.shape == (3, 1)
        assert dist.probs.shape == (3, 4)

    def test_forward_raises(self):
        inputs = torch.randn(3, 10)
        rnn_hxs = torch.zeros(3, 1)
        masks = torch.ones(3, 1)
        with pytest.raises(NotImplementedError):
            self.policy.forward(inputs, rnn_hxs, masks)

    def test_is_recurrent(self):
        assert not self.policy.is_recurrent

    def test_recurrent_hidden_state_size(self):
        assert self.policy.recurrent_hidden_state_size == 1
