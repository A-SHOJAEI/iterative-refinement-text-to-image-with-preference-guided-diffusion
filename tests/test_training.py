"""Tests for training functionality."""

import pytest
import torch
from torch.optim import AdamW

from iterative_refinement_text_to_image_with_preference_guided_diffusion.models.model import (
    PreferenceGuidedDiffusionModel,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.training.trainer import (
    DiffusionTrainer,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.data.loader import (
    get_dataloader,
)


class TestTrainer:
    """Test training loop functionality."""

    def test_trainer_initialization(self, device, temp_checkpoint_dir):
        """Test trainer initialization."""
        model = PreferenceGuidedDiffusionModel(
            model_channels=32,
            num_timesteps=50,
        ).to(device)

        train_loader = get_dataloader(
            split="train",
            batch_size=2,
            max_samples=10,
            num_workers=0,
        )

        val_loader = get_dataloader(
            split="validation",
            batch_size=2,
            max_samples=10,
            num_workers=0,
        )

        optimizer = AdamW(model.parameters(), lr=0.0001)

        trainer = DiffusionTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            checkpoint_dir=str(temp_checkpoint_dir),
            use_amp=False,
        )

        assert trainer.model is model
        assert trainer.current_epoch == 0
        assert trainer.global_step == 0

    def test_train_single_epoch(self, device, temp_checkpoint_dir):
        """Test training for one epoch."""
        model = PreferenceGuidedDiffusionModel(
            model_channels=32,
            num_timesteps=50,
        ).to(device)

        train_loader = get_dataloader(
            split="train",
            batch_size=2,
            max_samples=10,
            num_workers=0,
        )

        val_loader = get_dataloader(
            split="validation",
            batch_size=2,
            max_samples=10,
            num_workers=0,
        )

        optimizer = AdamW(model.parameters(), lr=0.0001)

        trainer = DiffusionTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            checkpoint_dir=str(temp_checkpoint_dir),
            log_interval=1,
            use_amp=False,
        )

        metrics = trainer.train_epoch()

        assert "train_loss" in metrics
        assert metrics["train_loss"] > 0
        assert trainer.global_step > 0

    def test_validation(self, device, temp_checkpoint_dir):
        """Test validation loop."""
        model = PreferenceGuidedDiffusionModel(
            model_channels=32,
            num_timesteps=50,
        ).to(device)

        val_loader = get_dataloader(
            split="validation",
            batch_size=2,
            max_samples=10,
            num_workers=0,
        )

        train_loader = val_loader  # Reuse for simplicity

        optimizer = AdamW(model.parameters(), lr=0.0001)

        trainer = DiffusionTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            checkpoint_dir=str(temp_checkpoint_dir),
            use_amp=False,
        )

        metrics = trainer.validate()

        assert "val_loss" in metrics
        assert metrics["val_loss"] > 0

    def test_checkpoint_save_load(self, device, temp_checkpoint_dir):
        """Test checkpoint saving and loading."""
        model = PreferenceGuidedDiffusionModel(
            model_channels=32,
            num_timesteps=50,
        ).to(device)

        train_loader = get_dataloader(split="train", batch_size=2, max_samples=10, num_workers=0)
        val_loader = get_dataloader(split="validation", batch_size=2, max_samples=10, num_workers=0)

        optimizer = AdamW(model.parameters(), lr=0.0001)

        trainer = DiffusionTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            checkpoint_dir=str(temp_checkpoint_dir),
            use_amp=False,
        )

        # Save checkpoint
        trainer.current_epoch = 5
        trainer.global_step = 100
        trainer.best_val_loss = 0.5

        metrics = {"train_loss": 0.6, "val_loss": 0.5}
        trainer.save_checkpoint(metrics, is_best=True)

        # Check file exists
        checkpoint_path = temp_checkpoint_dir / "best.pt"
        assert checkpoint_path.exists()

        # Load checkpoint
        new_trainer = DiffusionTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            checkpoint_dir=str(temp_checkpoint_dir),
            use_amp=False,
        )

        new_trainer.load_checkpoint(str(checkpoint_path))

        assert new_trainer.current_epoch == 5
        assert new_trainer.global_step == 100
        assert new_trainer.best_val_loss == 0.5
