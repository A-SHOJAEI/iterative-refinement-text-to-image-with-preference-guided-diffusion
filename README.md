# Iterative Refinement Text-to-Image with Preference-Guided Diffusion

A multi-stage text-to-image generation system that combines diffusion models with Direct Preference Optimization (DPO). The key innovation is a reward-weighted denoising objective that adaptively prioritizes generating images aligned with learned human preferences, using synthetic preference signals from comparative judgments.

## Features

- Custom reward-weighted denoising loss for preference alignment
- Adaptive timestep sampling to focus on challenging denoising steps
- Preference reward estimator trained on comparative image quality assessments
- Full training pipeline with early stopping and learning rate scheduling
- Comprehensive evaluation metrics: FID score, CLIP score, preference win rate, inference time

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Training

Train the full model with preference guidance:

```bash
python scripts/train.py --config configs/default.yaml
```

Train baseline model without preference guidance (ablation):

```bash
python scripts/train.py --config configs/ablation.yaml
```

### Evaluation

Evaluate a trained model:

```bash
python scripts/evaluate.py --checkpoint checkpoints/best.pt --output_dir results
```

### Inference

Generate an image from a text prompt:

```bash
python scripts/predict.py \
    --checkpoint checkpoints/best.pt \
    --prompt "a beautiful sunset over the ocean" \
    --output generated_image.png
```

## Project Structure

```
iterative-refinement-text-to-image-with-preference-guided-diffusion/
├── src/iterative_refinement_text_to_image_with_preference_guided_diffusion/
│   ├── data/              # Data loading and preprocessing
│   ├── models/            # Model architecture and custom components
│   ├── training/          # Training loop with LR scheduling
│   ├── evaluation/        # Evaluation metrics and analysis
│   └── utils/             # Configuration and utilities
├── tests/                 # Unit tests with pytest
├── configs/               # YAML configuration files
│   ├── default.yaml       # Full model with preference guidance
│   └── ablation.yaml      # Baseline without preference guidance
├── scripts/               # Training, evaluation, and inference scripts
└── requirements.txt       # Python dependencies
```

## Methodology

This approach introduces three novel components for preference-guided text-to-image generation:

1. **Reward-Weighted Denoising**: Unlike standard diffusion models that apply uniform denoising loss, we adaptively weight the denoising objective based on predicted human preferences. Images that the reward model predicts will be preferred receive higher loss weights, encouraging the diffusion model to prioritize generating high-quality, preference-aligned outputs.

2. **Preference Reward Estimator**: A neural network trained on synthetic preference pairs (comparative image quality judgments) that learns to predict which images humans would prefer. This estimator provides real-time feedback during training to guide the diffusion process.

3. **Adaptive Timestep Sampling**: Instead of uniformly sampling diffusion timesteps, the system dynamically focuses training on challenging timesteps where the model needs more learning, improving training efficiency and final image quality.

## Training Results

Training completed with early stopping after 18 epochs (patience=10). Best checkpoint saved at epoch 7.

| Metric | Value | Description |
|--------|-------|-------------|
| Best Validation Loss | 0.2110 | Achieved at epoch 7 |
| Final Train Loss | 0.2284 | At epoch 17 |
| Final Validation Loss | 0.2357 | At epoch 17 |
| Model Parameters | 23,902,148 | Total trainable parameters |
| Training Samples | 10,000 | Conceptual Captions dataset |
| Validation Samples | 1,000 | Hold-out validation set |
| Training Time | ~102 minutes | 18 epochs on CUDA |

Training curves saved to `results/training_curves.png`. Full training history available in `results/training_history.json`.

## Novel Components

1. **RewardWeightedDenoisingLoss**: Adapts denoising loss weights based on predicted human preferences
2. **PreferenceRewardEstimator**: Neural network that learns to predict preference scores for image-caption pairs
3. **AdaptiveTimestepSampler**: Dynamically focuses training on challenging timesteps

## Testing

Run the test suite:

```bash
pytest tests/ -v --cov=src
```

## License

MIT License - Copyright (c) 2026 Alireza Shojaei. See [LICENSE](LICENSE) for details.
