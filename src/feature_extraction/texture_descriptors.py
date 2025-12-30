"""
Texture Descriptors Module

Implements texture feature extraction using:
- Filter banks (Gaussian derivatives, Laplacian of Gaussian)
- Gabor filters
- Statistics of filter responses (mean, std, energy)
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy import ndimage
from scipy.signal import convolve2d


class TextureDescriptor:
    """
    Computes texture descriptors using filter bank responses.

    Supports Gaussian derivative filters, Laplacian of Gaussian,
    Sobel edge detectors, and Gabor filters.
    """

    def __init__(
        self,
        scales: List[float] = [1.0, 2.0, 4.0],
        use_gabor: bool = True,
        gabor_orientations: int = 4,
        gabor_wavelengths: List[float] = [4.0, 8.0]
    ):
        """
        Initialize texture descriptor.

        Args:
            scales: Sigma values for Gaussian-based filters
            use_gabor: Whether to include Gabor filter responses
            gabor_orientations: Number of Gabor orientations
            gabor_wavelengths: Wavelengths for Gabor filters
        """
        self.scales = scales
        self.use_gabor = use_gabor
        self.gabor_orientations = gabor_orientations
        self.gabor_wavelengths = gabor_wavelengths

        # Build filter bank
        self.filters = self._build_filter_bank()

    def _build_filter_bank(self) -> List[Tuple[str, np.ndarray]]:
        """Build the filter bank with all filters."""
        filters = []

        # Gaussian derivative filters at multiple scales
        for sigma in self.scales:
            # First-order derivatives
            gx = self._gaussian_derivative_x(sigma)
            gy = self._gaussian_derivative_y(sigma)
            filters.append((f"Gx_s{sigma}", gx))
            filters.append((f"Gy_s{sigma}", gy))

            # Laplacian of Gaussian
            log = self._laplacian_of_gaussian(sigma)
            filters.append((f"LoG_s{sigma}", log))

        # Sobel filters
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
        filters.append(("Sobel_x", sobel_x))
        filters.append(("Sobel_y", sobel_y))

        # Gabor filters
        if self.use_gabor:
            for wavelength in self.gabor_wavelengths:
                for i in range(self.gabor_orientations):
                    theta = i * np.pi / self.gabor_orientations
                    gabor = self._gabor_filter(wavelength, theta)
                    filters.append((f"Gabor_l{wavelength}_t{i}", gabor))

        return filters

    def _gaussian_derivative_x(self, sigma: float, size: int = None) -> np.ndarray:
        """Create first-order Gaussian derivative filter in x direction."""
        if size is None:
            size = int(6 * sigma) | 1  # Ensure odd size

        x = np.arange(-(size // 2), size // 2 + 1)
        y = np.arange(-(size // 2), size // 2 + 1)
        X, Y = np.meshgrid(x, y)

        # Gaussian derivative in x
        G = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
        Gx = -X / (sigma**2) * G
        Gx = Gx / (np.sum(np.abs(Gx)) + 1e-10)

        return Gx.astype(np.float32)

    def _gaussian_derivative_y(self, sigma: float, size: int = None) -> np.ndarray:
        """Create first-order Gaussian derivative filter in y direction."""
        if size is None:
            size = int(6 * sigma) | 1

        x = np.arange(-(size // 2), size // 2 + 1)
        y = np.arange(-(size // 2), size // 2 + 1)
        X, Y = np.meshgrid(x, y)

        # Gaussian derivative in y
        G = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
        Gy = -Y / (sigma**2) * G
        Gy = Gy / (np.sum(np.abs(Gy)) + 1e-10)

        return Gy.astype(np.float32)

    def _laplacian_of_gaussian(self, sigma: float, size: int = None) -> np.ndarray:
        """Create Laplacian of Gaussian filter."""
        if size is None:
            size = int(6 * sigma) | 1

        x = np.arange(-(size // 2), size // 2 + 1)
        y = np.arange(-(size // 2), size // 2 + 1)
        X, Y = np.meshgrid(x, y)

        # LoG formula
        r2 = X**2 + Y**2
        s2 = sigma**2
        LoG = (r2 - 2*s2) / (s2**2) * np.exp(-r2 / (2*s2))

        # Normalize
        LoG = LoG - LoG.mean()

        return LoG.astype(np.float32)

    def _gabor_filter(
        self,
        wavelength: float,
        theta: float,
        sigma: float = None,
        gamma: float = 0.5,
        psi: float = 0
    ) -> np.ndarray:
        """
        Create a Gabor filter kernel.

        Args:
            wavelength: Wavelength of sinusoidal component (lambda)
            theta: Orientation of the filter
            sigma: Standard deviation of Gaussian envelope
            gamma: Spatial aspect ratio
            psi: Phase offset
        """
        if sigma is None:
            sigma = wavelength * 0.56

        size = int(6 * sigma) | 1
        x = np.arange(-(size // 2), size // 2 + 1)
        y = np.arange(-(size // 2), size // 2 + 1)
        X, Y = np.meshgrid(x, y)

        # Rotation
        X_theta = X * np.cos(theta) + Y * np.sin(theta)
        Y_theta = -X * np.sin(theta) + Y * np.cos(theta)

        # Gabor formula
        gb = np.exp(-(X_theta**2 + gamma**2 * Y_theta**2) / (2 * sigma**2))
        gb = gb * np.cos(2 * np.pi * X_theta / wavelength + psi)

        return gb.astype(np.float32)

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract texture descriptor from an image region.

        Args:
            image: Input image region (H x W x C) or (H x W)

        Returns:
            Feature vector containing filter response statistics
        """
        # Convert to grayscale if needed
        if image.ndim == 3:
            gray = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
        else:
            gray = image.copy()

        gray = gray.astype(np.float32)

        # Compute filter responses and statistics
        features = []
        for name, filt in self.filters:
            response = convolve2d(gray, filt, mode='same', boundary='symm')

            # Compute statistics over the response
            mean_response = np.mean(response)
            std_response = np.std(response)
            energy = np.mean(response ** 2)

            features.extend([mean_response, std_response, energy])

        descriptor = np.array(features, dtype=np.float32)

        # Normalize
        norm = np.linalg.norm(descriptor) + 1e-8
        descriptor = descriptor / norm

        return descriptor

    @property
    def descriptor_dim(self) -> int:
        """Return dimensionality of the descriptor."""
        return len(self.filters) * 3  # 3 statistics per filter

    @property
    def num_filters(self) -> int:
        """Return number of filters in the bank."""
        return len(self.filters)


class LBPDescriptor:
    """
    Local Binary Pattern descriptor for texture analysis.

    An alternative texture descriptor that captures local texture patterns.
    """

    def __init__(self, radius: int = 1, n_points: int = 8):
        """
        Initialize LBP descriptor.

        Args:
            radius: Radius of circular neighborhood
            n_points: Number of sampling points
        """
        self.radius = radius
        self.n_points = n_points

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract LBP histogram from image.

        Args:
            image: Input image (grayscale or color)

        Returns:
            LBP histogram as feature vector
        """
        # Convert to grayscale if needed
        if image.ndim == 3:
            gray = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
        else:
            gray = image.copy()

        gray = gray.astype(np.float32)
        h, w = gray.shape

        # Compute LBP
        lbp = np.zeros((h - 2*self.radius, w - 2*self.radius), dtype=np.uint8)

        for i in range(self.n_points):
            angle = 2 * np.pi * i / self.n_points
            dx = self.radius * np.cos(angle)
            dy = self.radius * np.sin(angle)

            # Bilinear interpolation for neighbor value
            x1 = int(np.floor(dx))
            x2 = x1 + 1
            y1 = int(np.floor(dy))
            y2 = y1 + 1

            # Weights
            wx = dx - x1
            wy = dy - y1

            # Get neighbor values with interpolation
            for y in range(self.radius, h - self.radius):
                for x in range(self.radius, w - self.radius):
                    center = gray[y, x]

                    # Interpolated neighbor
                    n_val = (1-wx)*(1-wy)*gray[y+y1, x+x1] + \
                            wx*(1-wy)*gray[y+y1, x+x2] + \
                            (1-wx)*wy*gray[y+y2, x+x1] + \
                            wx*wy*gray[y+y2, x+x2]

                    if n_val >= center:
                        lbp[y-self.radius, x-self.radius] |= (1 << i)

        # Compute histogram
        hist, _ = np.histogram(lbp.flatten(), bins=2**self.n_points, range=(0, 2**self.n_points))
        hist = hist.astype(np.float32)
        hist = hist / (hist.sum() + 1e-10)

        return hist

    @property
    def descriptor_dim(self) -> int:
        """Return dimensionality of the descriptor."""
        return 2 ** self.n_points
