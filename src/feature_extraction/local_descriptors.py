"""
Local Interest Point Descriptors Module

Implements:
- Harris corner detection
- SIFT-style gradient histogram descriptors
- Aggregation of local descriptors to fixed-length vectors
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy import ndimage
from dataclasses import dataclass


@dataclass
class Keypoint:
    """Represents a detected keypoint."""
    x: int
    y: int
    response: float
    normalized_position: float = 0.0  # Position along edge (0-1)


class HarrisCornerDetector:
    """
    Harris corner detector for finding interest points in border strips.

    Detects corners by analyzing the structure (second-moment) matrix
    of image gradients in local neighborhoods.
    """

    def __init__(
        self,
        k: float = 0.04,
        threshold_percentile: float = 95,
        nms_window: int = 5,
        gaussian_sigma: float = 1.0
    ):
        """
        Initialize Harris detector.

        Args:
            k: Harris detector parameter (typically 0.04-0.06)
            threshold_percentile: Percentile for response thresholding
            nms_window: Window size for non-maximum suppression
            gaussian_sigma: Sigma for Gaussian weighting in structure matrix
        """
        self.k = k
        self.threshold_percentile = threshold_percentile
        self.nms_window = nms_window
        self.gaussian_sigma = gaussian_sigma

    def detect(self, image: np.ndarray, max_keypoints: int = 50) -> List[Keypoint]:
        """
        Detect Harris corners in an image.

        Args:
            image: Input image (grayscale or color)
            max_keypoints: Maximum number of keypoints to return

        Returns:
            List of detected keypoints
        """
        # Convert to grayscale
        if image.ndim == 3:
            gray = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
        else:
            gray = image.copy()

        gray = gray.astype(np.float64)

        # Compute image gradients
        Gx = ndimage.sobel(gray, axis=1, mode='reflect')
        Gy = ndimage.sobel(gray, axis=0, mode='reflect')

        # Compute products of derivatives
        Ixx = ndimage.gaussian_filter(Gx * Gx, self.gaussian_sigma)
        Iyy = ndimage.gaussian_filter(Gy * Gy, self.gaussian_sigma)
        Ixy = ndimage.gaussian_filter(Gx * Gy, self.gaussian_sigma)

        # Compute Harris response
        det_M = Ixx * Iyy - Ixy * Ixy
        trace_M = Ixx + Iyy
        R = det_M - self.k * (trace_M ** 2)

        # Threshold
        threshold = np.percentile(R, self.threshold_percentile)
        candidates = R > threshold

        # Non-maximum suppression
        R_suppressed = self._non_maximum_suppression(R, candidates)

        # Extract keypoints
        keypoints = []
        indices = np.where(R_suppressed > 0)
        for y, x in zip(indices[0], indices[1]):
            kp = Keypoint(x=int(x), y=int(y), response=float(R[y, x]))
            keypoints.append(kp)

        # Sort by response and limit
        keypoints.sort(key=lambda kp: -kp.response)
        keypoints = keypoints[:max_keypoints]

        return keypoints

    def _non_maximum_suppression(
        self,
        response: np.ndarray,
        candidates: np.ndarray
    ) -> np.ndarray:
        """Apply non-maximum suppression to Harris response."""
        result = np.zeros_like(response)
        h, w = response.shape
        half_win = self.nms_window // 2

        for y in range(half_win, h - half_win):
            for x in range(half_win, w - half_win):
                if not candidates[y, x]:
                    continue

                window = response[
                    y - half_win:y + half_win + 1,
                    x - half_win:x + half_win + 1
                ]

                if response[y, x] == window.max():
                    result[y, x] = response[y, x]

        return result


class GradientHistogramDescriptor:
    """
    Computes SIFT-style gradient histogram descriptors at keypoints.

    For each keypoint, extracts a patch and builds an orientation histogram
    from gradient magnitudes and orientations.
    """

    def __init__(
        self,
        patch_size: int = 16,
        num_bins: int = 8,
        gaussian_weight_sigma: float = None
    ):
        """
        Initialize gradient histogram descriptor.

        Args:
            patch_size: Size of patch around keypoint (K parameter)
            num_bins: Number of orientation bins (B_theta)
            gaussian_weight_sigma: Sigma for Gaussian weighting (default: patch_size/4)
        """
        self.patch_size = patch_size
        self.num_bins = num_bins
        self.gaussian_weight_sigma = gaussian_weight_sigma or (patch_size / 4)

    def compute(self, image: np.ndarray, keypoint: Keypoint) -> Optional[np.ndarray]:
        """
        Compute descriptor at a single keypoint.

        Args:
            image: Input image
            keypoint: Keypoint location

        Returns:
            Normalized descriptor vector, or None if patch is invalid
        """
        # Convert to grayscale
        if image.ndim == 3:
            gray = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
        else:
            gray = image.copy()

        gray = gray.astype(np.float64)
        h, w = gray.shape

        # Extract patch
        half = self.patch_size // 2
        x, y = keypoint.x, keypoint.y

        # Check bounds
        if x - half < 0 or x + half >= w or y - half < 0 or y + half >= h:
            return None

        patch = gray[y - half:y + half, x - half:x + half]

        # Compute gradients
        Gx = ndimage.sobel(patch, axis=1, mode='reflect')
        Gy = ndimage.sobel(patch, axis=0, mode='reflect')

        # Magnitude and orientation
        magnitude = np.sqrt(Gx**2 + Gy**2)
        orientation = np.arctan2(Gy, Gx) + np.pi  # [0, 2*pi]

        # Gaussian weighting
        py, px = np.mgrid[0:self.patch_size, 0:self.patch_size]
        center = self.patch_size / 2
        gaussian_weight = np.exp(
            -((px - center)**2 + (py - center)**2) / (2 * self.gaussian_weight_sigma**2)
        )

        weighted_magnitude = magnitude * gaussian_weight

        # Build orientation histogram
        bin_width = 2 * np.pi / self.num_bins
        histogram = np.zeros(self.num_bins, dtype=np.float64)

        for i in range(self.patch_size):
            for j in range(self.patch_size):
                bin_idx = int(orientation[i, j] / bin_width) % self.num_bins
                histogram[bin_idx] += weighted_magnitude[i, j]

        # Normalize
        norm = np.linalg.norm(histogram) + 1e-8
        descriptor = histogram / norm

        return descriptor.astype(np.float32)

    @property
    def descriptor_dim(self) -> int:
        """Return dimensionality of the descriptor."""
        return self.num_bins


class LocalDescriptor:
    """
    Combined local interest point descriptor.

    Detects keypoints using Harris corner detector and computes
    gradient histogram descriptors, then aggregates them.
    """

    def __init__(
        self,
        patch_size: int = 16,
        num_bins: int = 8,
        max_keypoints: int = 30,
        harris_k: float = 0.04
    ):
        """
        Initialize local descriptor extractor.

        Args:
            patch_size: Size of descriptor patch
            num_bins: Number of orientation bins
            max_keypoints: Maximum keypoints to detect
            harris_k: Harris detector k parameter
        """
        self.detector = HarrisCornerDetector(k=harris_k)
        self.descriptor_computer = GradientHistogramDescriptor(
            patch_size=patch_size,
            num_bins=num_bins
        )
        self.max_keypoints = max_keypoints
        self.num_bins = num_bins

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract aggregated local descriptor from image region.

        Args:
            image: Input image region

        Returns:
            Aggregated descriptor vector (mean of all keypoint descriptors)
        """
        # Detect keypoints
        keypoints = self.detector.detect(image, max_keypoints=self.max_keypoints)

        if len(keypoints) == 0:
            # Return zero vector if no keypoints
            return np.zeros(self.num_bins, dtype=np.float32)

        # Compute descriptors for each keypoint
        descriptors = []
        for kp in keypoints:
            desc = self.descriptor_computer.compute(image, kp)
            if desc is not None:
                descriptors.append(desc)

        if len(descriptors) == 0:
            return np.zeros(self.num_bins, dtype=np.float32)

        # Aggregate by averaging
        aggregated = np.mean(descriptors, axis=0)

        # Normalize
        norm = np.linalg.norm(aggregated) + 1e-8
        aggregated = aggregated / norm

        return aggregated.astype(np.float32)

    def extract_with_positions(
        self,
        image: np.ndarray,
        side: str = 'horizontal'
    ) -> List[Tuple[np.ndarray, float]]:
        """
        Extract descriptors with normalized position along side.

        Args:
            image: Input image (typically a border strip)
            side: 'horizontal' (top/bottom) or 'vertical' (left/right)

        Returns:
            List of (descriptor, normalized_position) tuples
        """
        keypoints = self.detector.detect(image, max_keypoints=self.max_keypoints)
        h, w = image.shape[:2]

        results = []
        for kp in keypoints:
            desc = self.descriptor_computer.compute(image, kp)
            if desc is not None:
                # Compute normalized position
                if side == 'horizontal':
                    tau = kp.x / w
                else:
                    tau = kp.y / h
                results.append((desc, tau))

        return results

    @property
    def descriptor_dim(self) -> int:
        """Return dimensionality of the aggregated descriptor."""
        return self.num_bins
