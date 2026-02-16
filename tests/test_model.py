"""Tests for model components."""

import pytest
import torch

from iterative_refinement_text_to_image_with_preference_guided_diffusion.models.model import (
    PreferenceGuidedDiffusionModel,
    TimeEmbedding,
    ResidualBlock,
    UNetDiffusion,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.models.components import (
    PreferenceRewardEstimator,
    RewardWeightedDenoisingLoss,
    AdaptiveTimestepSampler,
)


class TestComponents:
    """Test custom model components."""

    def test_preference_reward_estimator(self, sample_image, sample_text_embeds, device):
        """Test preference reward estimator forward pass."""
        model = PreferenceRewardEstimator(
            image_channels=3,
            image_size=256,
            text_embed_dim=768,
        ).to(device)

        images = sample_image.to(device)
        text_embeds = sample_text_embeds[:1].to(device)

        rewards = model(images, text_embeds)

        assert rewards.shape == (1, 1)
        assert not torch.isnan(rewards).any()

    def test_reward_weighted_loss(self, device):
        """Test reward-weighted denoising loss."""
        reward_estimator = PreferenceRewardEstimator().to(device)
        loss_fn = RewardWeightedDenoisingLoss(
            reward_estimator=reward_estimator,
            base_weight=1.0,
            reward_scale=0.5,
        )

        predicted = torch.randn(2, 3, 64, 64, device=device)
        target = torch.randn(2, 3, 64, 64, device=device)
        noisy_images = torch.randn(2, 3, 256, 256, device=device)
        text_embeds = torch.randn(2, 768, device=device)

        loss = loss_fn(predicted, target, noisy_images, text_embeds)

        assert loss.ndim == 0  # Scalar
        assert loss.item() > 0
        assert not torch.isnan(loss)

    def test_adaptive_timestep_sampler(self):
        """Test adaptive timestep sampler."""
        sampler = AdaptiveTimestepSampler(num_timesteps=100)

        timesteps = sampler.sample_timesteps(batch_size=8)

        assert timesteps.shape == (8,)
        assert timesteps.min() >= 0
        assert timesteps.max() < 100

        # Test weight update
        losses = torch.rand(8)
        sampler.update_weights(timesteps, losses)

        # Weights should be updated
        assert sampler.timestep_weights.sum() > 0


class TestDiffusionModel:
    """Test diffusion model architecture."""

    def test_time_embedding(self):
        """Test time embedding."""
        time_embed = TimeEmbedding(dim=256)
        timesteps = torch.tensor([0, 10, 50, 100])

        embeds = time_embed(timesteps)

        assert embeds.shape == (4, 256)
        assert not torch.isnan(embeds).any()

    def test_residual_block(self, device):
        """Test residual block forward pass."""
        block = ResidualBlock(
            in_channels=64,
            out_channels=128,
            time_embed_dim=256,
            text_embed_dim=768,
        ).to(device)

        x = torch.randn(2, 64, 32, 32, device=device)
        time_embed = torch.randn(2, 256, device=device)
        text_embed = torch.randn(2, 768, device=device)

        output = block(x, time_embed, text_embed)

        assert output.shape == (2, 128, 32, 32)
        assert not torch.isnan(output).any()

    def test_unet_diffusion(self, sample_image, sample_text_embeds, device):
        """Test U-Net diffusion model."""
        model = UNetDiffusion(
            image_channels=3,
            model_channels=64,
            time_embed_dim=256,
            text_embed_dim=768,
        ).to(device)

        images = sample_image.to(device)
        timesteps = torch.tensor([50], device=device)
        text_embeds = sample_text_embeds[:1].to(device)

        noise_pred = model(images, timesteps, text_embeds)

        assert noise_pred.shape == images.shape
        assert not torch.isnan(noise_pred).any()

    def test_preference_guided_model(self, sample_image, sample_text_embeds, device):
        """Test full preference-guided diffusion model."""
        model = PreferenceGuidedDiffusionModel(
            image_channels=3,
            image_size=256,
            model_channels=64,
            num_timesteps=100,
            use_preference_guidance=True,
        ).to(device)

        images = sample_image.to(device)
        text_embeds = sample_text_embeds[:1].to(device)

        outputs = model(images, text_embeds)

        assert "loss" in outputs
        assert "noise_pred" in outputs
        assert outputs["noise_pred"].shape == images.shape
        assert outputs["loss"].item() > 0

    def test_model_without_preference_guidance(self, sample_image, sample_text_embeds, device):
        """Test model without preference guidance (baseline)."""
        model = PreferenceGuidedDiffusionModel(
            image_channels=3,
            image_size=256,
            model_channels=64,
            num_timesteps=100,
            use_preference_guidance=False,
        ).to(device)

        images = sample_image.to(device)
        text_embeds = sample_text_embeds[:1].to(device)

        outputs = model(images, text_embeds)

        assert "loss" in outputs
        assert "rewards" not in outputs  # No reward estimation without guidance

    def test_add_noise(self, sample_image, device):
        """Test noise addition."""
        model = PreferenceGuidedDiffusionModel().to(device)

        images = sample_image.to(device)
        timesteps = torch.tensor([50], device=device)

        noisy_images, noise = model.add_noise(images, timesteps)

        assert noisy_images.shape == images.shape
        assert noise.shape == images.shape
        assert not torch.isnan(noisy_images).any()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for generation test")
    def test_generate(self, sample_text_embeds, device):
        """Test image generation."""
        model = PreferenceGuidedDiffusionModel(
            model_channels=32,  # Smaller for faster testing
            num_timesteps=50,
        ).to(device)

        model.eval()
        text_embeds = sample_text_embeds[:1].to(device)

        generated = model.generate(text_embeds, num_inference_steps=5)

        assert generated.shape == (1, 3, 256, 256)
        assert not torch.isnan(generated).any()
