"""Training loop with early stopping, LR scheduling, and checkpointing."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger("preference_guided_diffusion")


class DiffusionTrainer:
    """Trainer for preference-guided diffusion models."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        checkpoint_dir: str = "checkpoints",
        log_interval: int = 50,
        val_interval: int = 1,
        save_best_only: bool = True,
        early_stopping_patience: int = 10,
        gradient_clip_val: float = 1.0,
        use_amp: bool = True,
    ):
        """Initialize the trainer.

        Args:
            model: The diffusion model to train.
            train_loader: Training data loader.
            val_loader: Validation data loader.
            optimizer: Optimizer instance.
            device: Device to train on.
            checkpoint_dir: Directory to save checkpoints.
            log_interval: Frequency of logging (in batches).
            val_interval: Frequency of validation (in epochs).
            save_best_only: Whether to save only the best model.
            early_stopping_patience: Number of epochs to wait for improvement.
            gradient_clip_val: Maximum gradient norm for clipping.
            use_amp: Whether to use automatic mixed precision.
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.log_interval = log_interval
        self.val_interval = val_interval
        self.save_best_only = save_best_only
        self.early_stopping_patience = early_stopping_patience
        self.gradient_clip_val = gradient_clip_val
        self.use_amp = use_amp and torch.cuda.is_available()

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0

        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

        # Text encoder (simplified - using learnable embeddings)
        self.text_encoder = nn.Embedding(10000, 768).to(device)

        logger.info(f"Trainer initialized. Device: {device}, AMP: {self.use_amp}")

    def _get_text_embeds(self, captions: list) -> torch.Tensor:
        """Convert captions to text embeddings (simplified).

        Args:
            captions: List of text captions.

        Returns:
            Text embeddings tensor, shape (B, D).
        """
        # Simplified: hash caption to get embedding index
        indices = [hash(cap) % 10000 for cap in captions]
        indices = torch.tensor(indices, device=self.device)
        embeds = self.text_encoder(indices)

        return embeds

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch.

        Returns:
            Dictionary with training metrics.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")

        for batch_idx, batch in enumerate(pbar):
            images = batch["image"].to(self.device)
            captions = batch["caption"]

            # Get text embeddings
            text_embeds = self._get_text_embeds(captions)

            # Forward pass with mixed precision
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images, text_embeds)
                    loss = outputs["loss"]

                # Backward pass with gradient scaling
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()

                # Gradient clipping
                if self.gradient_clip_val > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.gradient_clip_val
                    )

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images, text_embeds)
                loss = outputs["loss"]

                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()

                # Gradient clipping
                if self.gradient_clip_val > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.gradient_clip_val
                    )

                self.optimizer.step()

            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1

            # Logging
            if batch_idx % self.log_interval == 0:
                avg_loss = total_loss / num_batches
                pbar.set_postfix({"loss": f"{avg_loss:.4f}"})

                try:
                    import mlflow
                    mlflow.log_metric("train_loss", loss.item(), step=self.global_step)
                except Exception:
                    pass

        avg_loss = total_loss / num_batches

        return {"train_loss": avg_loss}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model.

        Returns:
            Dictionary with validation metrics.
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.val_loader, desc="Validation")

        for batch in pbar:
            images = batch["image"].to(self.device)
            captions = batch["caption"]

            # Get text embeddings
            text_embeds = self._get_text_embeds(captions)

            # Forward pass
            outputs = self.model(images, text_embeds)
            loss = outputs["loss"]

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({"val_loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / num_batches

        return {"val_loss": avg_loss}

    def save_checkpoint(
        self,
        metrics: Dict[str, float],
        is_best: bool = False,
    ) -> None:
        """Save model checkpoint.

        Args:
            metrics: Current metrics dictionary.
            is_best: Whether this is the best model so far.
        """
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
            "best_val_loss": self.best_val_loss,
        }

        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        # Save latest checkpoint
        latest_path = self.checkpoint_dir / "latest.pt"
        torch.save(checkpoint, latest_path)
        logger.info(f"Saved checkpoint to {latest_path}")

        # Save best checkpoint
        if is_best or not self.save_best_only:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best checkpoint to {best_path}")

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]

        if self.scaler is not None and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        logger.info(f"Loaded checkpoint from {checkpoint_path}")

    def train(
        self,
        num_epochs: int,
        scheduler: Optional[Any] = None,
    ) -> Dict[str, list]:
        """Full training loop.

        Args:
            num_epochs: Number of epochs to train.
            scheduler: Optional learning rate scheduler.

        Returns:
            Dictionary with training history.
        """
        history = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": [],
        }

        logger.info(f"Starting training for {num_epochs} epochs")

        for epoch in range(num_epochs):
            self.current_epoch = epoch

            # Train
            train_metrics = self.train_epoch()
            history["train_loss"].append(train_metrics["train_loss"])

            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]["lr"]
            history["learning_rate"].append(current_lr)

            # Validate
            if (epoch + 1) % self.val_interval == 0:
                val_metrics = self.validate()
                history["val_loss"].append(val_metrics["val_loss"])

                # Log metrics
                logger.info(
                    f"Epoch {epoch}: train_loss={train_metrics['train_loss']:.4f}, "
                    f"val_loss={val_metrics['val_loss']:.4f}, lr={current_lr:.6f}"
                )

                try:
                    import mlflow
                    mlflow.log_metrics({
                        "val_loss": val_metrics["val_loss"],
                        "learning_rate": current_lr,
                    }, step=epoch)
                except Exception:
                    pass

                # Check for improvement
                is_best = val_metrics["val_loss"] < self.best_val_loss

                if is_best:
                    self.best_val_loss = val_metrics["val_loss"]
                    self.patience_counter = 0
                    logger.info(f"New best validation loss: {self.best_val_loss:.4f}")
                else:
                    self.patience_counter += 1
                    logger.info(
                        f"No improvement for {self.patience_counter} epochs "
                        f"(patience: {self.early_stopping_patience})"
                    )

                # Save checkpoint
                self.save_checkpoint(
                    metrics={**train_metrics, **val_metrics},
                    is_best=is_best,
                )

                # Early stopping
                if self.patience_counter >= self.early_stopping_patience:
                    logger.info("Early stopping triggered")
                    break

                # Learning rate scheduling
                if scheduler is not None:
                    if isinstance(scheduler, ReduceLROnPlateau):
                        scheduler.step(val_metrics["val_loss"])
                    else:
                        scheduler.step()
            else:
                # No validation this epoch, still save checkpoint
                self.save_checkpoint(
                    metrics=train_metrics,
                    is_best=False,
                )

        logger.info("Training completed")

        return history
