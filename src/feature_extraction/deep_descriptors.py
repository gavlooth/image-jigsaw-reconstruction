"""
Deep CNN Descriptors Module

Implements deep feature extraction using pre-trained CNNs.
Supports multiple architectures and layer extraction.
"""

import numpy as np
from typing import List, Optional, Tuple, Union
from enum import Enum

# Try to import PyTorch
try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class CNNBackbone(Enum):
    """Supported CNN backbones."""
    RESNET18 = "resnet18"
    RESNET50 = "resnet50"
    VGG16 = "vgg16"
    VGG19 = "vgg19"
    MOBILENET_V2 = "mobilenet_v2"


class DeepDescriptor:
    """
    Extracts deep features from image regions using pre-trained CNNs.

    Uses global average pooling on intermediate feature maps to produce
    fixed-length descriptors.
    """

    def __init__(
        self,
        backbone: CNNBackbone = CNNBackbone.RESNET18,
        layers: List[str] = None,
        input_size: Tuple[int, int] = (224, 224),
        device: str = None
    ):
        """
        Initialize deep descriptor extractor.

        Args:
            backbone: CNN architecture to use
            layers: List of layer names to extract features from
            input_size: Required input size for the CNN
            device: Device to run on ('cuda' or 'cpu')
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for deep descriptors. Install with: pip install torch torchvision")

        self.backbone_type = backbone
        self.input_size = input_size

        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Load model
        self.model = self._load_model(backbone)
        self.model.eval()
        self.model.to(self.device)

        # Set up feature extraction
        self.layers = layers or self._get_default_layers(backbone)
        self.features = {}
        self._register_hooks()

        # Image preprocessing
        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def _load_model(self, backbone: CNNBackbone) -> nn.Module:
        """Load pre-trained model."""
        if backbone == CNNBackbone.RESNET18:
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        elif backbone == CNNBackbone.RESNET50:
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        elif backbone == CNNBackbone.VGG16:
            model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        elif backbone == CNNBackbone.VGG19:
            model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        elif backbone == CNNBackbone.MOBILENET_V2:
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        return model

    def _get_default_layers(self, backbone: CNNBackbone) -> List[str]:
        """Get default layers to extract features from."""
        if backbone in [CNNBackbone.RESNET18, CNNBackbone.RESNET50]:
            return ['layer3', 'layer4']
        elif backbone in [CNNBackbone.VGG16, CNNBackbone.VGG19]:
            return ['features.23', 'features.30']
        elif backbone == CNNBackbone.MOBILENET_V2:
            return ['features.14', 'features.18']
        else:
            return []

    def _register_hooks(self):
        """Register forward hooks to capture intermediate features."""
        def get_hook(name):
            def hook(module, input, output):
                self.features[name] = output
            return hook

        # Register hooks for specified layers
        for name, module in self.model.named_modules():
            if name in self.layers:
                module.register_forward_hook(get_hook(name))

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract deep features from an image region.

        Args:
            image: Input image region (H x W x 3), RGB format

        Returns:
            Concatenated feature vector from all specified layers
        """
        # Ensure RGB format
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)

        # Ensure uint8
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1 else image.astype(np.uint8)

        # Preprocess
        input_tensor = self.preprocess(image)
        input_batch = input_tensor.unsqueeze(0).to(self.device)

        # Forward pass
        self.features = {}
        with torch.no_grad():
            _ = self.model(input_batch)

        # Extract and pool features
        feature_vectors = []
        for layer_name in self.layers:
            if layer_name in self.features:
                feat = self.features[layer_name]
                # Global average pooling
                pooled = feat.mean(dim=[2, 3])  # B x C
                feature_vectors.append(pooled.cpu().numpy().flatten())

        # Concatenate all layer features
        if feature_vectors:
            descriptor = np.concatenate(feature_vectors)
        else:
            # Fallback: use final layer output
            descriptor = self.features.get(
                list(self.features.keys())[-1] if self.features else None,
                torch.zeros(512)
            )
            if isinstance(descriptor, torch.Tensor):
                descriptor = descriptor.mean(dim=[2, 3]).cpu().numpy().flatten()

        # Normalize
        norm = np.linalg.norm(descriptor) + 1e-8
        descriptor = descriptor / norm

        return descriptor.astype(np.float32)

    def extract_multiscale(
        self,
        image: np.ndarray,
        scales: List[float] = [0.75, 1.0, 1.25]
    ) -> np.ndarray:
        """
        Extract multi-scale deep features.

        Args:
            image: Input image region
            scales: Scaling factors to use

        Returns:
            Concatenated multi-scale features
        """
        h, w = image.shape[:2]
        features = []

        for scale in scales:
            # Resize image
            new_h, new_w = int(h * scale), int(w * scale)
            if new_h < 32 or new_w < 32:
                continue

            # Simple resize using numpy
            scaled = self._resize_image(image, (new_h, new_w))
            feat = self.extract(scaled)
            features.append(feat)

        # Concatenate and normalize
        if features:
            descriptor = np.concatenate(features)
            norm = np.linalg.norm(descriptor) + 1e-8
            descriptor = descriptor / norm
            return descriptor
        else:
            return self.extract(image)

    def _resize_image(self, image: np.ndarray, new_size: Tuple[int, int]) -> np.ndarray:
        """Simple image resize using nearest neighbor interpolation."""
        h, w = image.shape[:2]
        new_h, new_w = new_size

        row_ratio = h / new_h
        col_ratio = w / new_w

        row_indices = (np.arange(new_h) * row_ratio).astype(int)
        col_indices = (np.arange(new_w) * col_ratio).astype(int)

        row_indices = np.clip(row_indices, 0, h - 1)
        col_indices = np.clip(col_indices, 0, w - 1)

        return image[row_indices][:, col_indices]

    @property
    def descriptor_dim(self) -> int:
        """
        Return approximate dimensionality of the descriptor.

        Note: Actual size depends on the model architecture and selected layers.
        """
        if self.backbone_type in [CNNBackbone.RESNET18]:
            return 256 + 512  # layer3 + layer4
        elif self.backbone_type == CNNBackbone.RESNET50:
            return 1024 + 2048
        elif self.backbone_type in [CNNBackbone.VGG16, CNNBackbone.VGG19]:
            return 512 + 512
        elif self.backbone_type == CNNBackbone.MOBILENET_V2:
            return 96 + 320
        else:
            return 512


class DeepDescriptorLite:
    """
    Lightweight deep descriptor that works without PyTorch.

    Uses simple learned-like features based on pooled convolutions.
    This is a fallback when PyTorch is not available.
    """

    def __init__(self, output_dim: int = 256):
        """
        Initialize lightweight descriptor.

        Args:
            output_dim: Output feature dimension
        """
        self.output_dim = output_dim
        # Use fixed random projection for consistency
        np.random.seed(42)
        self.projection_matrix = np.random.randn(output_dim, 3 * 64).astype(np.float32)
        self.projection_matrix /= np.linalg.norm(self.projection_matrix, axis=1, keepdims=True)

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract features using pooled spatial statistics.

        Args:
            image: Input image region (H x W x 3)

        Returns:
            Feature vector
        """
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)

        image = image.astype(np.float32)
        if image.max() > 1:
            image = image / 255.0

        h, w, c = image.shape

        # Divide into spatial bins
        n_bins = 8
        features = []

        for ch in range(c):
            channel = image[:, :, ch]

            # Spatial pyramid pooling
            for level in range(3):
                bins = 2 ** level
                bin_h = h // bins
                bin_w = w // bins

                for i in range(bins):
                    for j in range(bins):
                        region = channel[
                            i*bin_h:(i+1)*bin_h,
                            j*bin_w:(j+1)*bin_w
                        ]
                        # Statistics
                        features.append(np.mean(region))
                        features.append(np.std(region))
                        features.append(np.max(region) - np.min(region))

        features = np.array(features, dtype=np.float32)

        # Pad or truncate to match projection matrix
        if len(features) < self.projection_matrix.shape[1]:
            features = np.pad(features, (0, self.projection_matrix.shape[1] - len(features)))
        else:
            features = features[:self.projection_matrix.shape[1]]

        # Project to output dimension
        descriptor = self.projection_matrix @ features

        # Normalize
        norm = np.linalg.norm(descriptor) + 1e-8
        descriptor = descriptor / norm

        return descriptor

    @property
    def descriptor_dim(self) -> int:
        return self.output_dim


def get_deep_descriptor(use_torch: bool = True, **kwargs) -> Union[DeepDescriptor, DeepDescriptorLite]:
    """
    Factory function to get appropriate deep descriptor.

    Args:
        use_torch: Whether to use PyTorch-based descriptor
        **kwargs: Additional arguments for descriptor

    Returns:
        Deep descriptor instance
    """
    if use_torch and TORCH_AVAILABLE:
        return DeepDescriptor(**kwargs)
    else:
        return DeepDescriptorLite(**kwargs)
