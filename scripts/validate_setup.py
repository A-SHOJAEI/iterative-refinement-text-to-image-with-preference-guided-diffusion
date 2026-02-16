#!/usr/bin/env python
"""Validation script to test basic functionality."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch

print("="*60)
print("VALIDATING PROJECT SETUP")
print("="*60)

# Test imports
print("\n1. Testing imports...")
try:
    from iterative_refinement_text_to_image_with_preference_guided_diffusion.models.model import (
        PreferenceGuidedDiffusionModel,
    )
    from iterative_refinement_text_to_image_with_preference_guided_diffusion.models.components import (
        RewardWeightedDenoisingLoss,
        PreferenceRewardEstimator,
        AdaptiveTimestepSampler,
    )
    from iterative_refinement_text_to_image_with_preference_guided_diffusion.data.loader import (
        get_dataloader,
    )
    from iterative_refinement_text_to_image_with_preference_guided_diffusion.utils.config import (
        load_config,
    )
    print("   ✓ All imports successful")
except Exception as e:
    print(f"   ✗ Import failed: {e}")
    sys.exit(1)

# Test model instantiation
print("\n2. Testing model instantiation...")
try:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   Using device: {device}")

    model = PreferenceGuidedDiffusionModel(
        image_channels=3,
        image_size=64,  # Small for testing
        model_channels=32,
        num_timesteps=100,
        use_preference_guidance=True,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   ✓ Model created with {num_params:,} parameters")
except Exception as e:
    print(f"   ✗ Model instantiation failed: {e}")
    sys.exit(1)

# Test forward pass
print("\n3. Testing forward pass...")
try:
    batch_size = 2
    images = torch.randn(batch_size, 3, 64, 64, device=device)
    text_embeds = torch.randn(batch_size, 768, device=device)

    outputs = model(images, text_embeds)

    assert "loss" in outputs
    assert "noise_pred" in outputs
    assert outputs["loss"].item() > 0

    print(f"   ✓ Forward pass successful (loss: {outputs['loss'].item():.4f})")
except Exception as e:
    print(f"   ✗ Forward pass failed: {e}")
    sys.exit(1)

# Test custom components
print("\n4. Testing custom components...")
try:
    # Test reward estimator
    reward_est = PreferenceRewardEstimator(
        image_channels=3,
        image_size=64,
        text_embed_dim=768,
    ).to(device)

    rewards = reward_est(images, text_embeds)
    assert rewards.shape == (batch_size, 1)
    print(f"   ✓ PreferenceRewardEstimator working")

    # Test adaptive timestep sampler
    sampler = AdaptiveTimestepSampler(num_timesteps=100)
    timesteps = sampler.sample_timesteps(batch_size)
    assert timesteps.shape == (batch_size,)
    print(f"   ✓ AdaptiveTimestepSampler working")

    # Test reward-weighted loss
    loss_fn = RewardWeightedDenoisingLoss(reward_estimator=reward_est)
    pred = torch.randn(batch_size, 3, 64, 64, device=device)
    target = torch.randn(batch_size, 3, 64, 64, device=device)
    loss = loss_fn(pred, target, images, text_embeds)
    assert loss.item() > 0
    print(f"   ✓ RewardWeightedDenoisingLoss working")

except Exception as e:
    print(f"   ✗ Custom components failed: {e}")
    sys.exit(1)

# Test data loader
print("\n5. Testing data loader...")
try:
    loader = get_dataloader(
        split="train",
        batch_size=4,
        max_samples=20,
        image_size=(64, 64),
        num_workers=0,
        shuffle=False,
    )

    batch = next(iter(loader))
    assert "image" in batch
    assert "caption" in batch
    assert batch["image"].shape[0] == 4

    print(f"   ✓ Data loader working ({len(loader)} batches)")
except Exception as e:
    print(f"   ✗ Data loader failed: {e}")
    sys.exit(1)

# Test config loading
print("\n6. Testing configuration loading...")
try:
    config = load_config("configs/default.yaml")
    assert config["model"]["use_preference_guidance"] == True

    ablation_config = load_config("configs/ablation.yaml")
    assert ablation_config["model"]["use_preference_guidance"] == False

    print(f"   ✓ Configuration files loaded")
except Exception as e:
    print(f"   ✗ Config loading failed: {e}")
    sys.exit(1)

print("\n" + "="*60)
print("✓ ALL VALIDATION CHECKS PASSED")
print("="*60)
print("\nProject is ready to use!")
print("\nNext steps:")
print("  1. Install dependencies: pip install -r requirements.txt")
print("  2. Train model: python scripts/train.py")
print("  3. Evaluate: python scripts/evaluate.py --checkpoint checkpoints/best.pt")
print("  4. Generate images: python scripts/predict.py --checkpoint checkpoints/best.pt --prompt 'your prompt'")
