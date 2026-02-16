# Quick Reference Guide

## Installation

```bash
cd iterative-refinement-text-to-image-with-preference-guided-diffusion
pip install -r requirements.txt
```

## Validate Setup

```bash
python scripts/validate_setup.py
```

## Training

### Full Model (with preference guidance)
```bash
python scripts/train.py --config configs/default.yaml
```

### Baseline (ablation study)
```bash
python scripts/train.py --config configs/ablation.yaml
```

### Resume from checkpoint
```bash
python scripts/train.py --resume checkpoints/latest.pt
```

## Evaluation

### Full evaluation
```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best.pt \
    --output_dir results
```

### Quick evaluation (skip FID)
```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best.pt \
    --output_dir results \
    --skip_fid
```

## Inference

### Generate single image
```bash
python scripts/predict.py \
    --checkpoint checkpoints/best.pt \
    --prompt "a beautiful sunset over the ocean" \
    --output generated.png
```

### Custom parameters
```bash
python scripts/predict.py \
    --checkpoint checkpoints/best.pt \
    --prompt "your prompt here" \
    --output output.png \
    --num_inference_steps 100 \
    --guidance_scale 9.0 \
    --seed 42
```

## Testing

### Run all tests
```bash
pytest tests/ -v
```

### With coverage report
```bash
pytest tests/ -v --cov=src --cov-report=html
```

### Run specific test file
```bash
pytest tests/test_model.py -v
```

## Key Files

- `src/iterative_refinement_text_to_image_with_preference_guided_diffusion/models/components.py` - Custom components (3 novel contributions)
- `configs/default.yaml` - Full model configuration
- `configs/ablation.yaml` - Baseline configuration (no preference guidance)
- `scripts/train.py` - Training script with MLflow tracking
- `scripts/evaluate.py` - Evaluation with 4 metrics
- `scripts/predict.py` - Inference script

## Custom Components

1. **RewardWeightedDenoisingLoss** - Adaptive loss weighting based on preferences
2. **PreferenceRewardEstimator** - Neural network for preference prediction
3. **AdaptiveTimestepSampler** - Dynamic timestep sampling

## Configuration

Edit `configs/default.yaml` to modify:
- Model architecture (channels, timesteps)
- Training hyperparameters (batch size, learning rate)
- Data settings (image size, samples)
- Evaluation settings (inference steps, guidance scale)

## Common Issues

**Import errors**: Make sure you're in the project root directory

**CUDA out of memory**: Reduce batch_size in config file

**MLflow errors**: MLflow tracking is optional and wrapped in try/except

## Project Structure

```
├── src/                      # Source code
│   └── iterative_refinement_text_to_image_with_preference_guided_diffusion/
│       ├── data/             # Data loading
│       ├── models/           # Model + components
│       ├── training/         # Training loop
│       ├── evaluation/       # Metrics + analysis
│       └── utils/            # Config + helpers
├── tests/                    # Unit tests
├── configs/                  # YAML configs
├── scripts/                  # Executable scripts
└── results/                  # Output directory
```

## Metrics

- **FID Score**: < 25.0 (lower is better)
- **CLIP Score**: > 0.30 (higher is better)
- **Preference Win Rate**: > 65% (higher is better)
- **Inference Time**: < 8.0s (lower is better)

## License

MIT License - Copyright (c) 2026 Alireza Shojaei
