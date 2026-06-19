import torch
import torch.nn as nn
import pytest

from distributions import FixedCategorical, Categorical


class TestFixedCategorical:
    def test_sample_shape(self):
        probs = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
        dist = FixedCategorical(probs=probs)
        sample = dist.sample()
        # Should have an extra dimension added by unsqueeze(-1)
        assert sample.shape == (1, 1)

    def test_sample_values_in_range(self):
        probs = torch.tensor([[0.5, 0.3, 0.2]])
        dist = FixedCategorical(probs=probs)
        for _ in range(100):
            sample = dist.sample()
            assert sample.item() in [0, 1, 2]

    def test_log_probs_shape(self):
        probs = torch.tensor([[0.25, 0.25, 0.25, 0.25]] * 5)
        dist = FixedCategorical(probs=probs)
        actions = torch.tensor([[0], [1], [2], [3], [0]])
        log_probs = dist.log_probs(actions)
        assert log_probs.shape == (5, 1)

    def test_log_probs_values(self):
        # Uniform distribution over 4 categories => log_prob = ln(0.25)
        probs = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
        dist = FixedCategorical(probs=probs)
        actions = torch.tensor([[2]])
        log_probs = dist.log_probs(actions)
        expected = torch.log(torch.tensor(0.25))
        assert torch.allclose(log_probs, expected.unsqueeze(0).unsqueeze(0), atol=1e-5)

    def test_mode_returns_argmax(self):
        probs = torch.tensor([[0.1, 0.7, 0.2]])
        dist = FixedCategorical(probs=probs)
        mode = dist.mode()
        assert mode.item() == 1

    def test_mode_shape(self):
        probs = torch.tensor([[0.1, 0.7, 0.2]] * 3)
        dist = FixedCategorical(probs=probs)
        mode = dist.mode()
        assert mode.shape == (3, 1)

    def test_deterministic_distribution(self):
        # One-hot distribution should always sample the same action
        probs = torch.tensor([[0.0, 0.0, 1.0]])
        dist = FixedCategorical(probs=probs)
        for _ in range(50):
            assert dist.sample().item() == 2


class TestCategorical:
    def test_init_and_forward_shape(self):
        cat = Categorical(num_inputs=10, num_outputs=4)
        x = torch.randn(3, 10)
        dist = cat(x)
        assert isinstance(dist, FixedCategorical)
        # Should produce a distribution over 4 categories
        assert dist.probs.shape == (3, 4)

    def test_forward_produces_valid_probs(self):
        cat = Categorical(num_inputs=5, num_outputs=3)
        x = torch.randn(2, 5)
        dist = cat(x)
        # Probs should sum to 1
        assert torch.allclose(dist.probs.sum(dim=-1), torch.ones(2), atol=1e-5)
        # All probs should be non-negative
        assert (dist.probs >= 0).all()

    def test_linear_layer_dimensions(self):
        cat = Categorical(num_inputs=8, num_outputs=6)
        assert cat.linear.in_features == 8
        assert cat.linear.out_features == 6

    def test_gradient_flow(self):
        cat = Categorical(num_inputs=4, num_outputs=3)
        x = torch.randn(2, 4, requires_grad=True)
        dist = cat(x)
        action = dist.sample()
        log_prob = dist.log_probs(action)
        loss = -log_prob.mean()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == (2, 4)
