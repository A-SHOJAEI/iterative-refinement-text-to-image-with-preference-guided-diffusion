#!/usr/bin/env python
"""Training script for preference-guided diffusion model."""

import argparse
import sys
from pathlib import Path

# Add project root and src/ to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from iterative_refinement_text_to_image_with_preference_guided_diffusion.models.model import (
    PreferenceGuidedDiffusionModel,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.data.loader import (
    get_dataloader,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.training.trainer import (
    DiffusionTrainer,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.utils.config import (
    load_config,
    setup_logging,
    set_random_seeds,
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train preference-guided diffusion model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda or cpu)"
    )

    return parser.parse_args()


def create_scheduler(optimizer, config):
    """Create learning rate scheduler.

    Args:
        optimizer: Optimizer instance.
        config: Configuration dictionary.

    Returns:
        Learning rate scheduler instance or None.
    """
    scheduler_config = config.get("training", {}).get("scheduler", {})
    scheduler_type = scheduler_config.get("type", "cosine")

    if scheduler_type == "cosine":
        num_epochs = config["training"]["num_epochs"]
        warmup_epochs = scheduler_config.get("warmup_epochs", 5)
        min_lr = scheduler_config.get("min_lr", 0.00001)

        return CosineAnnealingLR(
            optimizer,
            T_max=num_epochs - warmup_epochs,
            eta_min=min_lr
        )

    elif scheduler_type == "reduce_on_plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )

    else:
        return None


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}")
    config = load_config(args.config)

    # Set random seeds
    seed = config.get("seed", 42)
    set_random_seeds(seed)
    print(f"Random seed set to {seed}")

    # Setup logging
    log_file = config.get("paths", {}).get("log_file", "results/training.log")
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(
        log_level=config.get("logging", {}).get("level", "INFO"),
        log_file=log_file
    )

    logger.info("="*60)
    logger.info("PREFERENCE-GUIDED DIFFUSION TRAINING")
    logger.info("="*60)
    logger.info(f"Configuration: {args.config}")

    # Setup MLflow
    try:
        import mlflow
        use_mlflow = config.get("logging", {}).get("use_mlflow", False)

        if use_mlflow:
            mlflow.set_experiment(
                config.get("logging", {}).get("experiment_name", "preference_guided_diffusion")
            )
            mlflow.start_run(
                run_name=config.get("logging", {}).get("run_name", "default_run")
            )
            mlflow.log_params({
                "seed": seed,
                "batch_size": config["training"]["batch_size"],
                "learning_rate": config["training"]["learning_rate"],
                "num_epochs": config["training"]["num_epochs"],
                "use_preference_guidance": config["model"]["use_preference_guidance"],
            })
            logger.info("MLflow tracking enabled")
    except Exception as e:
        logger.warning(f"MLflow not available: {e}")
        use_mlflow = False

    # Device setup
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Using device: {device}")

    # Create data loaders
    logger.info("Creating data loaders...")

    data_config = config.get("data", {})
    training_config = config.get("training", {})

    train_loader = get_dataloader(
        split="train",
        batch_size=training_config.get("batch_size", 16),
        max_samples=data_config.get("max_train_samples", 10000),
        image_size=(data_config.get("image_size", 256), data_config.get("image_size", 256)),
        num_workers=data_config.get("num_workers", 4),
        shuffle=True,
    )

    val_loader = get_dataloader(
        split="validation",
        batch_size=training_config.get("batch_size", 16),
        max_samples=data_config.get("max_val_samples", 1000),
        image_size=(data_config.get("image_size", 256), data_config.get("image_size", 256)),
        num_workers=data_config.get("num_workers", 4),
        shuffle=False,
    )

    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Create model
    logger.info("Creating model...")

    model_config = config.get("model", {})
    model = PreferenceGuidedDiffusionModel(
        image_channels=model_config.get("image_channels", 3),
        image_size=model_config.get("image_size", 256),
        model_channels=model_config.get("model_channels", 128),
        time_embed_dim=model_config.get("time_embed_dim", 256),
        text_embed_dim=model_config.get("text_embed_dim", 768),
        num_timesteps=model_config.get("num_timesteps", 1000),
        use_preference_guidance=model_config.get("use_preference_guidance", True),
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {num_params:,}")
    logger.info(f"Preference guidance: {model_config.get('use_preference_guidance', True)}")

    # Create optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=training_config.get("learning_rate", 0.0001),
        weight_decay=training_config.get("weight_decay", 0.01),
    )

    # Create scheduler
    scheduler = create_scheduler(optimizer, config)
    if scheduler:
        logger.info(f"Learning rate scheduler: {type(scheduler).__name__}")

    # Create trainer
    checkpoint_dir = config.get("paths", {}).get("checkpoint_dir", "checkpoints")

    trainer = DiffusionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        checkpoint_dir=checkpoint_dir,
        log_interval=training_config.get("log_interval", 50),
        val_interval=training_config.get("val_interval", 1),
        early_stopping_patience=training_config.get("early_stopping_patience", 10),
        gradient_clip_val=training_config.get("gradient_clip_val", 1.0),
        use_amp=training_config.get("use_amp", True),
    )

    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Train
    logger.info("Starting training...")

    try:
        history = trainer.train(
            num_epochs=training_config.get("num_epochs", 100),
            scheduler=scheduler,
        )

        # Save training history
        results_dir = Path(config.get("paths", {}).get("results_dir", "results"))
        results_dir.mkdir(parents=True, exist_ok=True)

        import json
        history_path = results_dir / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)

        logger.info(f"Training history saved to {history_path}")

        # Plot training curves
        try:
            from iterative_refinement_text_to_image_with_preference_guided_diffusion.evaluation.analysis import (
                plot_training_curves,
            )

            plot_path = results_dir / "training_curves.png"
            plot_training_curves(history, str(plot_path))

            if use_mlflow:
                mlflow.log_artifact(str(plot_path))

        except Exception as e:
            logger.warning(f"Failed to plot training curves: {e}")

        logger.info("Training completed successfully!")

        # Log final metrics
        if history.get("val_loss"):
            final_val_loss = history["val_loss"][-1]
            logger.info(f"Final validation loss: {final_val_loss:.4f}")

            if use_mlflow:
                mlflow.log_metric("final_val_loss", final_val_loss)

    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise

    finally:
        if use_mlflow:
            try:
                mlflow.end_run()
            except Exception:
                pass


if __name__ == "__main__":
    main()
