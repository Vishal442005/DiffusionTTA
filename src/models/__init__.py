"""
Model architectures, Riemannian resting encoders, latent diffusion, and BFT adapters for DiffusionTTA.
"""

from src.models.bft_adapter import BFTAdapter, NeuroTransformBank, ReliabilityRanker
from src.models.latent_diffusion import (
    EEG_VQVAE,
    ConditionalUNet1D,
    EEGLatentDiffusion,
    VectorQuantizer,
)
from src.models.mi_encoder import (
    EEGNetBaseline,
    FBConformer,
    ShallowConvNetBaseline,
)
from src.models.resting_state_encoder import (
    RestingStateEncoder,
    RiemannianCovarianceExtractor,
    SpectralFeatureExtractor,
)

__all__ = [
    "RestingStateEncoder",
    "SpectralFeatureExtractor",
    "RiemannianCovarianceExtractor",
    "VectorQuantizer",
    "EEG_VQVAE",
    "ConditionalUNet1D",
    "EEGLatentDiffusion",
    "FBConformer",
    "EEGNetBaseline",
    "ShallowConvNetBaseline",
    "NeuroTransformBank",
    "ReliabilityRanker",
    "BFTAdapter",
]
