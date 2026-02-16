"""Iterative Refinement Text-to-Image with Preference-Guided Diffusion.

A multi-stage text-to-image generation system using diffusion models refined
by preference learning signals through Direct Preference Optimization (DPO).
"""

__version__ = "0.1.0"
__author__ = "Alireza Shojaei"

from iterative_refinement_text_to_image_with_preference_guided_diffusion.models.model import (
    PreferenceGuidedDiffusionModel,
)
from iterative_refinement_text_to_image_with_preference_guided_diffusion.models.components import (
    RewardWeightedDenoisingLoss,
    PreferenceRewardEstimator,
)

__all__ = [
    "PreferenceGuidedDiffusionModel",
    "RewardWeightedDenoisingLoss",
    "PreferenceRewardEstimator",
]
