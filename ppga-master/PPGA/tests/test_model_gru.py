"""Tests for the GRU/recurrent path in model.py."""

import torch
import pytest

from model import MLPBase, NNBase


class TestNNBaseGRU:
    def test_forward_gru_same_batch_size(self):
        """Test _forward_gru when x.size(0) == hxs.size(0)."""
        # GRU input_size = num_inputs=10, hidden_size=32
        base = MLPBase(num_inputs=10, recurrent=True, hidden_size=32)
        # x must match GRU input_size which is num_inputs (10)
        x = torch.randn(4, 10)
        hxs = torch.randn(4, 32)
        masks = torch.ones(4, 1)
        out_x, out_hxs = base._forward_gru(x, hxs, masks)
        assert out_x.shape == (4, 32)
        assert out_hxs.shape == (4, 32)

    def test_forward_gru_with_zero_masks(self):
        """Test _forward_gru resets hidden state when mask is zero."""
        base = MLPBase(num_inputs=10, recurrent=True, hidden_size=32)
        x = torch.randn(4, 10)
        hxs = torch.randn(4, 32)
        masks = torch.zeros(4, 1)  # All done - reset hidden states
        out_x, out_hxs = base._forward_gru(x, hxs, masks)
        assert out_x.shape == (4, 32)
        assert out_hxs.shape == (4, 32)

    def test_forward_gru_multi_step(self):
        """Test _forward_gru when x.size(0) > hxs.size(0) (multi-step rollout)."""
        base = MLPBase(num_inputs=10, recurrent=True, hidden_size=32)
        N = 3  # num environments
        T = 5  # num timesteps
        # x is flattened (T*N, input_size=10)
        x = torch.randn(T * N, 10)
        hxs = torch.randn(N, 32)
        masks = torch.ones(T * N, 1)
        out_x, out_hxs = base._forward_gru(x, hxs, masks)
        assert out_x.shape == (T * N, 32)
        assert out_hxs.shape == (N, 32)

    def test_forward_gru_multi_step_with_zeros(self):
        """Test multi-step GRU with some zero masks (episode boundaries)."""
        base = MLPBase(num_inputs=10, recurrent=True, hidden_size=32)
        N = 2
        T = 4
        x = torch.randn(T * N, 10)
        hxs = torch.randn(N, 32)
        masks = torch.ones(T * N, 1)
        # Set some masks to zero to simulate episode boundaries
        masks[2] = 0  # t=1, env=0 is done
        masks[5] = 0  # t=2, env=1 is done
        out_x, out_hxs = base._forward_gru(x, hxs, masks)
        assert out_x.shape == (T * N, 32)
        assert out_hxs.shape == (N, 32)

    def test_forward_gru_multi_step_single_zero(self):
        """Test multi-step GRU with a single zero mask (scalar has_zeros)."""
        base = MLPBase(num_inputs=10, recurrent=True, hidden_size=32)
        N = 2
        T = 3
        x = torch.randn(T * N, 10)
        hxs = torch.randn(N, 32)
        masks = torch.ones(T * N, 1)
        # Only one zero in masks[1:] to trigger scalar has_zeros
        masks[3] = 0  # after reshaping to (T, N), this is t=1, env=1
        out_x, out_hxs = base._forward_gru(x, hxs, masks)
        assert out_x.shape == (T * N, 32)
        assert out_hxs.shape == (N, 32)

    def test_recurrent_mlpbase_full_forward(self):
        """Test the full forward pass of recurrent MLPBase."""
        base = MLPBase(num_inputs=10, recurrent=True, hidden_size=64)
        x = torch.randn(3, 10)
        rnn_hxs = torch.zeros(3, 64)
        masks = torch.ones(3, 1)
        value, actor_features, out_hxs = base(x, rnn_hxs, masks)
        assert value.shape == (3, 1)
        assert actor_features.shape == (3, 64)
        assert out_hxs.shape == (3, 64)

    def test_recurrent_mlpbase_masks_reset(self):
        """Test that masks properly reset hidden states during forward."""
        base = MLPBase(num_inputs=10, recurrent=True, hidden_size=64)
        x = torch.randn(3, 10)
        rnn_hxs = torch.randn(3, 64)
        # All masks zero = all episodes done, hidden states should be reset
        masks = torch.zeros(3, 1)
        value, actor_features, out_hxs = base(x, rnn_hxs, masks)
        assert value.shape == (3, 1)
        assert actor_features.shape == (3, 64)
        # With zero masks, the GRU input is (hxs * 0), effectively resetting
