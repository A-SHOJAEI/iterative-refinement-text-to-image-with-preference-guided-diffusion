"""Results analysis and visualization utilities."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from iterative_refinement_text_to_image_with_preference_guided_diffusion.data.preprocessing import denormalize_image

logger = logging.getLogger("preference_guided_diffusion")


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: str,
) -> None:
    """Plot training and validation curves.

    Args:
        history: Dictionary with training history (losses, metrics, etc.).
        save_path: Path to save the plot.
    """
    logger.info("Plotting training curves...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    if "train_loss" in history:
        axes[0].plot(history["train_loss"], label="Train Loss", linewidth=2)
    if "val_loss" in history:
        axes[0].plot(history["val_loss"], label="Val Loss", linewidth=2)

    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss", fontsize=12)
    axes[0].set_title("Training and Validation Loss", fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Learning rate
    if "learning_rate" in history:
        axes[1].plot(history["learning_rate"], linewidth=2, color='green')
        axes[1].set_xlabel("Epoch", fontsize=12)
        axes[1].set_ylabel("Learning Rate", fontsize=12)
        axes[1].set_title("Learning Rate Schedule", fontsize=14)
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Saved training curves to {save_path}")


def visualize_generated_images(
    images: torch.Tensor,
    captions: List[str],
    save_path: str,
    num_images: int = 8,
) -> None:
    """Visualize generated images with their captions.

    Args:
        images: Generated images tensor, shape (B, C, H, W).
        captions: List of text captions.
        save_path: Path to save the visualization.
        num_images: Number of images to visualize.
    """
    logger.info("Visualizing generated images...")

    num_images = min(num_images, len(images))
    images = images[:num_images]
    captions = captions[:num_images]

    # Denormalize images
    images = denormalize_image(images)

    # Create grid
    rows = 2
    cols = (num_images + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = axes.flatten() if num_images > 1 else [axes]

    for idx, (img, caption) in enumerate(zip(images, captions)):
        # Convert to numpy
        img_np = img.permute(1, 2, 0).cpu().numpy()

        axes[idx].imshow(img_np)
        axes[idx].set_title(caption[:50], fontsize=10)
        axes[idx].axis('off')

    # Hide unused subplots
    for idx in range(num_images, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Saved generated images to {save_path}")


def generate_comparison_report(
    baseline_metrics: Dict[str, float],
    model_metrics: Dict[str, float],
    save_path: str,
) -> None:
    """Generate a comparison report between baseline and full model.

    Args:
        baseline_metrics: Metrics from baseline model.
        model_metrics: Metrics from full model with preference guidance.
        save_path: Path to save the report (JSON format).
    """
    logger.info("Generating comparison report...")

    report = {
        "baseline": baseline_metrics,
        "preference_guided": model_metrics,
        "improvements": {}
    }

    # Compute improvements
    for key in baseline_metrics:
        if key in model_metrics:
            baseline_val = baseline_metrics[key]
            model_val = model_metrics[key]

            # For metrics where lower is better (FID, inference_time)
            if "fid" in key.lower() or "time" in key.lower():
                improvement = ((baseline_val - model_val) / baseline_val) * 100
                report["improvements"][key] = {
                    "absolute": baseline_val - model_val,
                    "relative_percent": improvement,
                    "direction": "decrease is better"
                }
            # For metrics where higher is better (CLIP, win_rate)
            else:
                improvement = ((model_val - baseline_val) / baseline_val) * 100
                report["improvements"][key] = {
                    "absolute": model_val - baseline_val,
                    "relative_percent": improvement,
                    "direction": "increase is better"
                }

    # Save report
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, 'w') as f:
        json.dump(report, f, indent=2)

    logger.info(f"Saved comparison report to {save_path}")

    # Print summary
    logger.info("\n" + "="*60)
    logger.info("COMPARISON SUMMARY")
    logger.info("="*60)

    for metric, improvement in report["improvements"].items():
        logger.info(
            f"{metric}: {improvement['relative_percent']:.2f}% "
            f"({improvement['direction']})"
        )

    logger.info("="*60 + "\n")


def create_metrics_table(
    metrics: Dict[str, float],
    save_path: str,
) -> None:
    """Create a formatted metrics table.

    Args:
        metrics: Dictionary of metric names and values.
        save_path: Path to save the table (text format).
    """
    logger.info("Creating metrics table...")

    # Format table
    lines = [
        "="*60,
        "EVALUATION METRICS",
        "="*60,
    ]

    for metric_name, value in metrics.items():
        formatted_name = metric_name.replace("_", " ").title()

        if isinstance(value, float):
            if "time" in metric_name.lower():
                lines.append(f"{formatted_name:<40} {value:.3f} seconds")
            elif "rate" in metric_name.lower():
                lines.append(f"{formatted_name:<40} {value:.2f}%")
            else:
                lines.append(f"{formatted_name:<40} {value:.4f}")
        else:
            lines.append(f"{formatted_name:<40} {value}")

    lines.append("="*60)

    table_str = "\n".join(lines)

    # Save to file
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, 'w') as f:
        f.write(table_str)

    # Also print to console
    logger.info("\n" + table_str + "\n")

    logger.info(f"Saved metrics table to {save_path}")
