"""
Feature Extraction Module

Contains implementations of various feature descriptors:
- Color descriptors (histograms in RGB, HSV, Lab)
- Texture descriptors (filter banks, Gabor filters)
- Local interest point descriptors (Harris corners, gradient histograms)
- Deep CNN descriptors (using pre-trained networks)
"""

from .color_descriptors import ColorDescriptor
from .texture_descriptors import TextureDescriptor
from .local_descriptors import LocalDescriptor
from .deep_descriptors import DeepDescriptor

__all__ = [
    "ColorDescriptor",
    "TextureDescriptor",
    "LocalDescriptor",
    "DeepDescriptor",
]
