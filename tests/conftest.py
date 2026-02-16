"""Pytest configuration and fixtures."""

import pytest
import torch
import numpy as np
from pathlib import Path


@pytest.fixture
def device():
    """Get compute device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def sample_image():
    """Generate a sample image tensor."""
    return torch.randn(1, 3, 256, 256)


@pytest.fixture
def sample_batch():
    """Generate a sample batch of images and captions."""
    images = torch.randn(4, 3, 256, 256)
    captions = [
        "a beautiful sunset",
        "a cute puppy",
        "a modern cityscape",
        "colorful flowers"
    ]
    return {"image": images, "caption": captions}


@pytest.fixture
def sample_text_embeds():
    """Generate sample text embeddings."""
    return torch.randn(4, 768)


@pytest.fixture
def sample_config():
    """Generate a sample configuration dictionary."""
    return {
        "model": {
            "image_channels": 3,
            "image_size": 256,
            "model_channels": 64,
            "time_embed_dim": 256,
            "text_embed_dim": 768,
            "num_timesteps": 100,
            "use_preference_guidance": True,
        },
        "training": {
            "batch_size": 4,
            "learning_rate": 0.0001,
            "num_epochs": 2,
            "gradient_clip_val": 1.0,
            "early_stopping_patience": 3,
        },
        "data": {
            "image_size": 256,
            "max_samples": 100,
            "num_workers": 0,
        },
    }


@pytest.fixture
def temp_checkpoint_dir(tmp_path):
    """Create a temporary directory for checkpoints."""
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    return checkpoint_dir
