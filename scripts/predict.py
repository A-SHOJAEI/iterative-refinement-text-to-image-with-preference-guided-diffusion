#!/usr/bin/env python
"""Inference script for generating images from text prompts."""

import argparse
import sys
from pathlib import Path

# Add project root and src/ to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from PIL import Image
import numpy as np

from iterative_refinement_text_to_image_with_preference_guided_diffusion.models.model import (
    PreferenceGuidedDiffusionModel,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.data.preprocessing import (
    preprocess_caption,
    denormalize_image,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.utils.config import (
    load_config,
    setup_logging,
    set_random_seeds,
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Generate images from text prompts")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Text prompt for image generation"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output.png",
        help="Path to save generated image"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=50,
        help="Number of denoising steps"
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=7.5,
        help="Classifier-free guidance scale"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda or cpu)"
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


def get_text_embedding(prompt: str, device: torch.device) -> torch.Tensor:
    """Convert text prompt to embedding.

    Args:
        prompt: Text prompt string.
        device: Device to create embedding on.

    Returns:
        Text embedding tensor of shape (1, 768).
    """
    # Preprocess caption
    processed = preprocess_caption(prompt)

    # Simple hash-based embedding (in production, use actual text encoder)
    text_idx = hash(processed) % 10000
    text_idx = torch.tensor([text_idx], device=device)

    # Create embedding
    text_encoder = torch.nn.Embedding(10000, 768).to(device)
    text_embed = text_encoder(text_idx)

    return text_embed


def save_image(tensor: torch.Tensor, output_path: str) -> None:
    """Save image tensor to file.

    Args:
        tensor: Image tensor of shape (1, C, H, W) or (C, H, W).
        output_path: Path to save image.
    """
    # Remove batch dimension if present
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    # Denormalize
    tensor = denormalize_image(tensor)

    # Convert to numpy
    image_np = tensor.permute(1, 2, 0).cpu().numpy()
    image_np = (image_np * 255).astype(np.uint8)

    # Save
    image = Image.fromarray(image_np)
    image.save(output_path)

    print(f"Saved generated image to {output_path}")


def main():
    """Main inference function."""
    args = parse_args()

    # Set random seed
    set_random_seeds(args.seed)

    # Load configuration
    try:
        config = load_config(args.config)
    except Exception:
        # Use default config if file not found
        config = {
            "model": {
                "image_channels": 3,
                "image_size": 256,
                "model_channels": 128,
                "time_embed_dim": 256,
                "text_embed_dim": 768,
                "num_timesteps": 1000,
                "use_preference_guidance": True,
            }
        }

    # Device setup
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    try:
        model = load_model(args.checkpoint, config, device)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Get text embedding
    print(f"\nPrompt: {args.prompt}")
    text_embed = get_text_embedding(args.prompt, device)

    # Generate image
    print(f"\nGenerating image with {args.num_inference_steps} steps...")

    try:
        with torch.no_grad():
            generated_image = model.generate(
                text_embed,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
            )

        print("Image generation complete")

        # Compute reward score if available
        if model.reward_estimator is not None:
            with torch.no_grad():
                reward = model.reward_estimator(generated_image, text_embed)
                reward_score = torch.sigmoid(reward).item()
                print(f"Estimated preference score: {reward_score:.4f}")

        # Save image
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_image(generated_image, str(output_path))

        print("\nGeneration complete!")

    except Exception as e:
        print(f"Error during generation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
