"""Tests for data loading and preprocessing."""

import pytest
import torch
from PIL import Image
import numpy as np

from iterative_refinement_text_to_image_with_preference_guided_diffusion.data.loader import (
    ConceptualCaptionsDataset,
    PreferencePairDataset,
    get_dataloader,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.data.preprocessing import (
    preprocess_caption,
    augment_image,
    denormalize_image,
)


class TestPreprocessing:
    """Test data preprocessing functions."""

    def test_preprocess_caption_basic(self):
        """Test basic caption preprocessing."""
        caption = "  A Beautiful  SUNSET  over the Ocean!  "
        processed = preprocess_caption(caption)

        assert isinstance(processed, str)
        assert processed == "a beautiful sunset over the ocean!"

    def test_preprocess_caption_special_chars(self):
        """Test caption preprocessing with special characters."""
        caption = "A dog @ the park #sunset"
        processed = preprocess_caption(caption)

        # Special characters should be removed except basic punctuation
        assert "@" not in processed
        assert "#" not in processed

    def test_preprocess_caption_max_length(self):
        """Test caption length truncation."""
        long_caption = " ".join(["word"] * 100)
        processed = preprocess_caption(long_caption, max_length=50)

        assert len(processed.split()) <= 50

    def test_augment_image_basic(self):
        """Test basic image augmentation."""
        image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
        tensor = augment_image(image, size=(256, 256), apply_augmentation=False)

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 256, 256)
        assert tensor.min() >= -1.5
        assert tensor.max() <= 1.5

    def test_augment_image_with_augmentation(self):
        """Test image augmentation with transforms."""
        image = Image.fromarray(np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8))
        tensor = augment_image(image, size=(256, 256), apply_augmentation=True)

        assert tensor.shape == (3, 256, 256)

    def test_denormalize_image(self):
        """Test image denormalization."""
        normalized = torch.randn(1, 3, 64, 64)
        denorm = denormalize_image(normalized)

        assert denorm.shape == normalized.shape
        assert denorm.min() >= 0
        assert denorm.max() <= 1


class TestDataLoader:
    """Test data loading functionality."""

    def test_conceptual_captions_dataset(self):
        """Test ConceptualCaptionsDataset initialization and indexing."""
        dataset = ConceptualCaptionsDataset(split="train", max_samples=10)

        assert len(dataset) == 10

        sample = dataset[0]
        assert "image" in sample
        assert "caption" in sample
        assert isinstance(sample["image"], torch.Tensor)
        assert isinstance(sample["caption"], str)
        assert sample["image"].shape == (3, 256, 256)

    def test_preference_pair_dataset(self):
        """Test PreferencePairDataset."""
        base_dataset = ConceptualCaptionsDataset(split="train", max_samples=50)
        pair_dataset = PreferencePairDataset(base_dataset, num_pairs=20)

        assert len(pair_dataset) == 20

        pair = pair_dataset[0]
        assert "preferred_image" in pair
        assert "dispreferred_image" in pair
        assert "preferred_caption" in pair
        assert "dispreferred_caption" in pair
        assert "preference_strength" in pair

    def test_get_dataloader(self):
        """Test dataloader creation."""
        loader = get_dataloader(
            split="train",
            batch_size=4,
            max_samples=20,
            num_workers=0,
            shuffle=False,
        )

        batch = next(iter(loader))
        assert "image" in batch
        assert "caption" in batch
        assert batch["image"].shape[0] == 4
        assert len(batch["caption"]) == 4
