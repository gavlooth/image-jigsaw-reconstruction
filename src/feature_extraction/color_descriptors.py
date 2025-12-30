"""
Color Descriptors Module

Implements color histogram-based descriptors for image regions.
Supports RGB, HSV, and Lab color spaces.
"""

import numpy as np
from typing import Optional, Tuple, List
from enum import Enum


class ColorSpace(Enum):
    RGB = "rgb"
    HSV = "hsv"
    LAB = "lab"


class ColorDescriptor:
    """
    Computes color histogram descriptors for image regions.

    The descriptor captures the distribution of colors in a region,
    which is useful for matching adjacent puzzle pieces.
    """

    def __init__(
        self,
        color_space: ColorSpace = ColorSpace.HSV,
        bins_per_channel: int = 16,
        normalize: bool = True
    ):
        """
        Initialize color descriptor.

        Args:
            color_space: Color space to use for histogram computation
            bins_per_channel: Number of bins per channel (B parameter)
            normalize: Whether to normalize histogram to sum to 1
        """
        self.color_space = color_space
        self.bins_per_channel = bins_per_channel
        self.normalize = normalize

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract color histogram descriptor from an image region.

        Args:
            image: Input image region (H x W x 3), assumed RGB

        Returns:
            Feature vector of concatenated per-channel histograms
        """
        # Convert to target color space
        converted = self._convert_color_space(image)

        # Compute per-channel histograms
        histograms = []
        for c in range(converted.shape[2]):
            channel = converted[:, :, c].flatten()
            hist = self._compute_histogram(channel, c)
            histograms.append(hist)

        # Concatenate histograms
        descriptor = np.concatenate(histograms)

        if self.normalize:
            norm = np.linalg.norm(descriptor) + 1e-8
            descriptor = descriptor / norm

        return descriptor

    def _convert_color_space(self, image: np.ndarray) -> np.ndarray:
        """Convert image from RGB to target color space."""
        if self.color_space == ColorSpace.RGB:
            return image.astype(np.float32)
        elif self.color_space == ColorSpace.HSV:
            return self._rgb_to_hsv(image)
        elif self.color_space == ColorSpace.LAB:
            return self._rgb_to_lab(image)
        else:
            raise ValueError(f"Unknown color space: {self.color_space}")

    def _rgb_to_hsv(self, rgb: np.ndarray) -> np.ndarray:
        """Convert RGB image to HSV color space."""
        rgb = rgb.astype(np.float32) / 255.0
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

        max_val = np.maximum(np.maximum(r, g), b)
        min_val = np.minimum(np.minimum(r, g), b)
        diff = max_val - min_val + 1e-8

        # Hue
        h = np.zeros_like(max_val)
        mask_r = (max_val == r) & (diff > 1e-8)
        mask_g = (max_val == g) & (diff > 1e-8)
        mask_b = (max_val == b) & (diff > 1e-8)

        h[mask_r] = (60 * ((g[mask_r] - b[mask_r]) / diff[mask_r]) + 360) % 360
        h[mask_g] = (60 * ((b[mask_g] - r[mask_g]) / diff[mask_g]) + 120) % 360
        h[mask_b] = (60 * ((r[mask_b] - g[mask_b]) / diff[mask_b]) + 240) % 360

        # Saturation
        s = np.zeros_like(max_val)
        s[max_val > 0] = diff[max_val > 0] / max_val[max_val > 0]

        # Value
        v = max_val

        return np.stack([h, s * 255, v * 255], axis=-1)

    def _rgb_to_lab(self, rgb: np.ndarray) -> np.ndarray:
        """Convert RGB image to Lab color space."""
        # Normalize to [0, 1]
        rgb = rgb.astype(np.float32) / 255.0

        # RGB to XYZ
        # sRGB to linear RGB
        mask = rgb > 0.04045
        rgb_linear = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)

        # Linear RGB to XYZ (D65 illuminant)
        M = np.array([
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041]
        ])

        xyz = np.einsum('ij,hwj->hwi', M, rgb_linear)

        # Reference white (D65)
        ref_white = np.array([0.95047, 1.0, 1.08883])
        xyz = xyz / ref_white

        # XYZ to Lab
        delta = 6 / 29
        mask = xyz > delta ** 3
        f = np.where(mask, xyz ** (1/3), xyz / (3 * delta ** 2) + 4 / 29)

        L = 116 * f[:, :, 1] - 16
        a = 500 * (f[:, :, 0] - f[:, :, 1])
        b = 200 * (f[:, :, 1] - f[:, :, 2])

        # Scale to [0, 255] range approximately
        L = L * 255 / 100
        a = (a + 128)
        b = (b + 128)

        return np.stack([L, a, b], axis=-1)

    def _compute_histogram(self, channel: np.ndarray, channel_idx: int) -> np.ndarray:
        """Compute normalized histogram for a single channel."""
        # Determine range based on color space and channel
        if self.color_space == ColorSpace.HSV and channel_idx == 0:
            # Hue channel: 0-360
            range_min, range_max = 0, 360
        else:
            range_min, range_max = 0, 255

        hist, _ = np.histogram(
            channel,
            bins=self.bins_per_channel,
            range=(range_min, range_max)
        )

        # Normalize to probability distribution
        hist = hist.astype(np.float32)
        if hist.sum() > 0:
            hist = hist / hist.sum()

        return hist

    def compute_joint_histogram(
        self,
        image: np.ndarray,
        bins: Tuple[int, int, int] = (8, 8, 8)
    ) -> np.ndarray:
        """
        Compute joint 3D color histogram.

        Args:
            image: Input image region
            bins: Number of bins for each channel

        Returns:
            Flattened joint histogram
        """
        converted = self._convert_color_space(image)

        # Determine ranges
        if self.color_space == ColorSpace.HSV:
            ranges = [(0, 360), (0, 255), (0, 255)]
        else:
            ranges = [(0, 255), (0, 255), (0, 255)]

        # Reshape for histogram computation
        pixels = converted.reshape(-1, 3)

        # Compute 3D histogram
        hist, _ = np.histogramdd(
            pixels,
            bins=bins,
            range=ranges
        )

        # Flatten and normalize
        hist = hist.flatten().astype(np.float32)
        if hist.sum() > 0:
            hist = hist / hist.sum()

        return hist

    @property
    def descriptor_dim(self) -> int:
        """Return dimensionality of the descriptor."""
        return 3 * self.bins_per_channel


class ColorDistances:
    """Utility class for computing distances between color histograms."""

    @staticmethod
    def euclidean(h1: np.ndarray, h2: np.ndarray) -> float:
        """Euclidean distance between histograms."""
        return np.linalg.norm(h1 - h2)

    @staticmethod
    def chi_squared(h1: np.ndarray, h2: np.ndarray) -> float:
        """Chi-squared distance between histograms."""
        eps = 1e-10
        return 0.5 * np.sum(((h1 - h2) ** 2) / (h1 + h2 + eps))

    @staticmethod
    def histogram_intersection(h1: np.ndarray, h2: np.ndarray) -> float:
        """Histogram intersection (similarity, not distance)."""
        return np.sum(np.minimum(h1, h2))

    @staticmethod
    def bhattacharyya(h1: np.ndarray, h2: np.ndarray) -> float:
        """Bhattacharyya distance between histograms."""
        bc = np.sum(np.sqrt(h1 * h2))
        return -np.log(bc + 1e-10)

    @staticmethod
    def cosine_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
        """Cosine similarity between histograms."""
        norm1 = np.linalg.norm(h1) + 1e-10
        norm2 = np.linalg.norm(h2) + 1e-10
        return np.dot(h1, h2) / (norm1 * norm2)
