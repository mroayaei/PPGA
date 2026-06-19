"""Tests for helper methods in a2c.py that can be tested in isolation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest

from model import FCNetwork


class CosineSimHelper:
    """Extracted cosine_similarity_global logic for testing without Sacred deps."""

    @staticmethod
    def cosine_similarity_global(model1, model2):
        params1 = []
        params2 = []

        for (name1, param1), (name2, param2) in zip(
            model1.named_parameters(), model2.named_parameters()
        ):
            if name1 == name2 and param1.shape == param2.shape:
                params1.append(param1.flatten())
                params2.append(param2.flatten())

        all_params1 = torch.cat(params1)
        all_params2 = torch.cat(params2)

        cos_sim = F.cosine_similarity(
            all_params1.unsqueeze(0), all_params2.unsqueeze(0)
        )
        return cos_sim.item()


class TestCosineSimilarityGlobal:
    def test_same_model_similarity_is_one(self):
        model = FCNetwork((10, 32, 5))
        sim = CosineSimHelper.cosine_similarity_global(model, model)
        assert abs(sim - 1.0) < 1e-5

    def test_different_models_similarity_range(self):
        model1 = FCNetwork((10, 32, 5))
        model2 = FCNetwork((10, 32, 5))
        sim = CosineSimHelper.cosine_similarity_global(model1, model2)
        assert -1.0 <= sim <= 1.0

    def test_negative_model_similarity(self):
        model1 = FCNetwork((4, 8, 2))
        model2 = FCNetwork((4, 8, 2))
        # Make model2 the negative of model1
        with torch.no_grad():
            for p1, p2 in zip(model1.parameters(), model2.parameters()):
                p2.copy_(-p1)
        sim = CosineSimHelper.cosine_similarity_global(model1, model2)
        assert abs(sim - (-1.0)) < 1e-5

    def test_orthogonal_models(self):
        # Create two models with known orthogonal param vectors
        model1 = nn.Linear(2, 1, bias=False)
        model2 = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model1.weight.copy_(torch.tensor([[1.0, 0.0]]))
            model2.weight.copy_(torch.tensor([[0.0, 1.0]]))
        sim = CosineSimHelper.cosine_similarity_global(model1, model2)
        assert abs(sim) < 1e-5

    def test_scaled_model_similarity_is_one(self):
        model1 = FCNetwork((4, 8, 2))
        model2 = FCNetwork((4, 8, 2))
        with torch.no_grad():
            for p1, p2 in zip(model1.parameters(), model2.parameters()):
                p2.copy_(p1 * 3.0)
        sim = CosineSimHelper.cosine_similarity_global(model1, model2)
        assert abs(sim - 1.0) < 1e-5

    def test_copied_model_similarity(self):
        model1 = FCNetwork((10, 32, 5))
        model2 = FCNetwork((10, 32, 5))
        model2.hard_update(model1)
        sim = CosineSimHelper.cosine_similarity_global(model1, model2)
        assert abs(sim - 1.0) < 1e-5
