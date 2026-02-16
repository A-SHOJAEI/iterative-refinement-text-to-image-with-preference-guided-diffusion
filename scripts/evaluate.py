#!/usr/bin/env python
"""Evaluation script for preference-guided diffusion model."""

import argparse
import json
import sys
from pathlib import Path

# Add project root and src/ to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np

from iterative_refinement_text_to_image_with_preference_guided_diffusion.models.model import (
    PreferenceGuidedDiffusionModel,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.data.loader import (
    get_dataloader,
    create_preference_pairs,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.evaluation.metrics import (
    compute_fid_score,
    compute_clip_score,
    compute_preference_win_rate,
    compute_inference_time,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.evaluation.analysis import (
    visualize_generated_images,
    create_metrics_table,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.utils.config import (
    load_config,
    setup_logging,
    set_random_seeds,
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate preference-guided diffusion model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Directory to save evaluation results"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda or cpu)"
    )
    parser.add_argument(
        "--skip_fid",
        action="store_true",
        help="Skip FID computation (expensive)"
    )

    return parser.parse_args()


def load_model(checkpoint_path: str, config: dict, device: torch.device):
    """Load model from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file.
        config: Configuration dictionary.
        device: Device to load model on.

    Returns:
        Loaded model instance.
    """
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

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    return model


def main():
    """Main evaluation function."""
    args = parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}")
    config = load_config(args.config)

    # Set random seeds
    seed = config.get("seed", 42)
    set_random_seeds(seed)

    # Setup logging
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / "evaluation.log"
    logger = setup_logging(
        log_level=config.get("logging", {}).get("level", "INFO"),
        log_file=str(log_file)
    )

    logger.info("="*60)
    logger.info("PREFERENCE-GUIDED DIFFUSION EVALUATION")
    logger.info("="*60)

    # Device setup
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Using device: {device}")

    # Load model
    logger.info(f"Loading model from {args.checkpoint}")
    model = load_model(args.checkpoint, config, device)

    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {num_params:,}")

    # Load test data
    logger.info("Loading test data...")

    eval_config = config.get("evaluation", {})
    data_config = config.get("data", {})

    test_loader = get_dataloader(
        split="test",
        batch_size=eval_config.get("batch_size", 16),
        max_samples=data_config.get("max_test_samples", 500),
        image_size=(data_config.get("image_size", 256), data_config.get("image_size", 256)),
        num_workers=data_config.get("num_workers", 4),
        shuffle=False,
    )

    logger.info(f"Test batches: {len(test_loader)}")

    # Initialize metrics dictionary
    metrics = {}

    # 1. Compute validation loss
    logger.info("\n" + "="*60)
    logger.info("Computing validation loss...")
    logger.info("="*60)

    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)

            # Get text embeddings (simplified)
            captions = batch["caption"]
            text_indices = [hash(cap) % 10000 for cap in captions]
            text_indices = torch.tensor(text_indices, device=device)

            # Simple text encoder
            text_encoder = torch.nn.Embedding(10000, 768).to(device)
            text_embeds = text_encoder(text_indices)

            # Forward pass
            outputs = model(images, text_embeds)
            loss = outputs["loss"]

            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches
    metrics["test_loss"] = avg_loss
    logger.info(f"Test loss: {avg_loss:.4f}")

    # 2. Generate images for evaluation
    logger.info("\n" + "="*60)
    logger.info("Generating images for evaluation...")
    logger.info("="*60)

    num_samples = min(100, len(test_loader.dataset))
    generated_images = []
    real_images = []
    captions_list = []

    text_encoder = torch.nn.Embedding(10000, 768).to(device)

    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            if len(generated_images) >= num_samples:
                break

            images = batch["image"]
            captions = batch["caption"]

            # Generate images
            text_indices = [hash(cap) % 10000 for cap in captions]
            text_indices = torch.tensor(text_indices, device=device)
            text_embeds = text_encoder(text_indices)

            gen_images = model.generate(
                text_embeds,
                num_inference_steps=eval_config.get("num_inference_steps", 50)
            )

            generated_images.append(gen_images.cpu())
            real_images.append(images)
            captions_list.extend(captions)

            if (i + 1) % 10 == 0:
                logger.info(f"Generated {len(generated_images) * images.shape[0]} images")

    generated_images = torch.cat(generated_images, dim=0)[:num_samples]
    real_images = torch.cat(real_images, dim=0)[:num_samples]
    captions_list = captions_list[:num_samples]

    logger.info(f"Generated {len(generated_images)} images")

    # 3. Compute CLIP score
    logger.info("\n" + "="*60)
    logger.info("Computing CLIP score...")
    logger.info("="*60)

    clip_score = compute_clip_score(
        generated_images,
        captions_list,
        device
    )
    metrics["clip_score"] = clip_score

    # 4. Compute FID score (optional, expensive)
    if not args.skip_fid:
        logger.info("\n" + "="*60)
        logger.info("Computing FID score...")
        logger.info("="*60)

        fid_score = compute_fid_score(
            real_images,
            generated_images,
            device,
            batch_size=50
        )
        metrics["fid_score"] = fid_score
    else:
        logger.info("Skipping FID computation")
        metrics["fid_score"] = None

    # 5. Compute preference win rate (if model has reward estimator)
    if model.reward_estimator is not None:
        logger.info("\n" + "="*60)
        logger.info("Computing preference win rate...")
        logger.info("="*60)

        try:
            preference_loader = create_preference_pairs(
                base_split="test",
                num_pairs=min(500, data_config.get("num_preference_pairs", 1000)),
                batch_size=eval_config.get("batch_size", 16),
                image_size=(data_config.get("image_size", 256), data_config.get("image_size", 256)),
                num_workers=0,
            )

            win_rate = compute_preference_win_rate(
                model,
                preference_loader,
                device
            )
            metrics["preference_win_rate"] = win_rate

        except Exception as e:
            logger.warning(f"Failed to compute preference win rate: {e}")
            metrics["preference_win_rate"] = None
    else:
        logger.info("Model has no reward estimator, skipping preference win rate")
        metrics["preference_win_rate"] = None

    # 6. Compute inference time
    logger.info("\n" + "="*60)
    logger.info("Computing inference time...")
    logger.info("="*60)

    dummy_text = torch.randn(1, 768, device=device)
    inference_time = compute_inference_time(
        model,
        dummy_text,
        device,
        num_runs=10,
        num_inference_steps=eval_config.get("num_inference_steps", 50)
    )
    metrics["inference_time_seconds"] = inference_time

    # 7. Visualize generated images
    logger.info("\n" + "="*60)
    logger.info("Visualizing generated images...")
    logger.info("="*60)

    vis_path = output_dir / "generated_samples.png"
    visualize_generated_images(
        generated_images[:8],
        captions_list[:8],
        str(vis_path),
        num_images=8
    )

    # 8. Save results
    logger.info("\n" + "="*60)
    logger.info("Saving results...")
    logger.info("="*60)

    # Save metrics as JSON
    metrics_json = output_dir / "evaluation_metrics.json"
    with open(metrics_json, 'w') as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Saved metrics to {metrics_json}")

    # Save metrics as CSV
    metrics_csv = output_dir / "evaluation_metrics.csv"
    with open(metrics_csv, 'w') as f:
        f.write("metric,value\n")
        for key, value in metrics.items():
            if value is not None:
                f.write(f"{key},{value}\n")

    logger.info(f"Saved metrics to {metrics_csv}")

    # Create formatted table
    table_path = output_dir / "metrics_table.txt"
    create_metrics_table(metrics, str(table_path))

    # 9. Print summary
    logger.info("\n" + "="*60)
    logger.info("EVALUATION COMPLETE")
    logger.info("="*60)
    logger.info(f"Results saved to {output_dir}")
    logger.info("="*60)


if __name__ == "__main__":
    main()
