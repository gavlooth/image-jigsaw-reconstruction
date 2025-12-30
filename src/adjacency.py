"""
Adjacency Modeling Module

Computes compatibility scores between puzzle pieces based on:
- Side-level features (border strips)
- Tile-level features (whole pieces)
- Multiple descriptor families (color, texture, deep, local)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum

from .puzzle_generator import Puzzle, PuzzlePiece, BorderStrip
from .feature_extraction import ColorDescriptor, TextureDescriptor, LocalDescriptor
from .feature_extraction.color_descriptors import ColorSpace

# Try to import deep descriptors
try:
    from .feature_extraction import DeepDescriptor
    from .feature_extraction.deep_descriptors import TORCH_AVAILABLE, get_deep_descriptor
except ImportError:
    TORCH_AVAILABLE = False


class DescriptorType(Enum):
    """Types of descriptors."""
    COLOR = "color"
    TEXTURE = "texture"
    LOCAL = "local"
    DEEP = "deep"


@dataclass
class DescriptorWeights:
    """Weights for combining different descriptors."""
    color_side: float = 1.0
    color_tile: float = 0.3
    texture_side: float = 0.8
    texture_tile: float = 0.2
    local_side: float = 0.5
    local_tile: float = 0.1
    deep_side: float = 1.2
    deep_tile: float = 0.4

    # Global weights for each descriptor family
    alpha_color: float = 1.0
    alpha_texture: float = 0.8
    alpha_local: float = 0.5
    alpha_deep: float = 1.5


@dataclass
class PieceFeatures:
    """Contains all extracted features for a single piece."""
    piece_index: int
    tile_features: Dict[str, np.ndarray] = field(default_factory=dict)
    side_features: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)


class AdjacencyModel:
    """
    Computes and stores compatibility scores between puzzle pieces.

    Handles feature extraction, distance computation, and score combination.
    """

    SIDES = ['top', 'right', 'bottom', 'left']
    ADJACENT_SIDES = {
        'right': 'left',
        'left': 'right',
        'top': 'bottom',
        'bottom': 'top'
    }

    def __init__(
        self,
        use_color: bool = True,
        use_texture: bool = True,
        use_local: bool = True,
        use_deep: bool = True,
        border_width: int = 10,
        weights: DescriptorWeights = None,
        color_space: ColorSpace = ColorSpace.HSV,
        similarity_sigma: float = 0.5
    ):
        """
        Initialize adjacency model.

        Args:
            use_color: Whether to use color descriptors
            use_texture: Whether to use texture descriptors
            use_local: Whether to use local interest point descriptors
            use_deep: Whether to use deep CNN descriptors
            border_width: Width of border strips in pixels
            weights: Weights for combining descriptors
            color_space: Color space for color descriptors
            similarity_sigma: Sigma for Gaussian similarity kernel
        """
        self.use_color = use_color
        self.use_texture = use_texture
        self.use_local = use_local
        self.use_deep = use_deep and TORCH_AVAILABLE
        self.border_width = border_width
        self.weights = weights or DescriptorWeights()
        self.similarity_sigma = similarity_sigma

        # Initialize extractors
        self.border_extractor = BorderStrip(border_width=border_width)

        if use_color:
            self.color_descriptor = ColorDescriptor(color_space=color_space)

        if use_texture:
            self.texture_descriptor = TextureDescriptor()

        if use_local:
            self.local_descriptor = LocalDescriptor()

        if self.use_deep:
            self.deep_descriptor = get_deep_descriptor(use_torch=True)

        # Storage for computed features
        self.piece_features: Dict[int, PieceFeatures] = {}
        self.compatibility_matrix: Optional[np.ndarray] = None

    def extract_features(self, puzzle: Puzzle) -> Dict[int, PieceFeatures]:
        """
        Extract all features for all pieces in the puzzle.

        Args:
            puzzle: Puzzle object containing all pieces

        Returns:
            Dictionary mapping piece indices to their features
        """
        self.piece_features = {}

        for piece in puzzle.pieces:
            features = self._extract_piece_features(piece)
            self.piece_features[piece.index] = features

        return self.piece_features

    def _extract_piece_features(self, piece: PuzzlePiece) -> PieceFeatures:
        """Extract all features for a single piece."""
        features = PieceFeatures(piece_index=piece.index)
        image = piece.image

        # Extract tile-level features
        if self.use_color:
            features.tile_features['color'] = self.color_descriptor.extract(image)

        if self.use_texture:
            features.tile_features['texture'] = self.texture_descriptor.extract(image)

        if self.use_local:
            features.tile_features['local'] = self.local_descriptor.extract(image)

        if self.use_deep:
            features.tile_features['deep'] = self.deep_descriptor.extract(image)

        # Extract side-level features
        borders = self.border_extractor.extract(piece)

        for side in self.SIDES:
            features.side_features[side] = {}
            border = borders[side]

            if self.use_color:
                features.side_features[side]['color'] = self.color_descriptor.extract(border)

            if self.use_texture:
                features.side_features[side]['texture'] = self.texture_descriptor.extract(border)

            if self.use_local:
                features.side_features[side]['local'] = self.local_descriptor.extract(border)

            if self.use_deep:
                features.side_features[side]['deep'] = self.deep_descriptor.extract(border)

        return features

    def compute_compatibility(
        self,
        piece_i: int,
        side_s: str,
        piece_j: int,
        side_t: str,
        rotation_i: int = 0,
        rotation_j: int = 0
    ) -> float:
        """
        Compute compatibility score between two piece sides.

        Args:
            piece_i: Index of first piece
            side_s: Side of first piece ('top', 'right', 'bottom', 'left')
            piece_j: Index of second piece
            side_t: Side of second piece
            rotation_i: Rotation applied to piece i
            rotation_j: Rotation applied to piece j

        Returns:
            Combined compatibility score (higher = more compatible)
        """
        feat_i = self.piece_features.get(piece_i)
        feat_j = self.piece_features.get(piece_j)

        if feat_i is None or feat_j is None:
            return 0.0

        # Adjust sides for rotation
        actual_side_s = self._get_rotated_side(side_s, rotation_i)
        actual_side_t = self._get_rotated_side(side_t, rotation_j)

        # Compute compatibility for each descriptor type
        total_score = 0.0

        if self.use_color:
            score = self._compute_descriptor_compatibility(
                feat_i, feat_j, actual_side_s, actual_side_t, 'color',
                self.weights.color_side, self.weights.color_tile
            )
            total_score += self.weights.alpha_color * score

        if self.use_texture:
            score = self._compute_descriptor_compatibility(
                feat_i, feat_j, actual_side_s, actual_side_t, 'texture',
                self.weights.texture_side, self.weights.texture_tile
            )
            total_score += self.weights.alpha_texture * score

        if self.use_local:
            score = self._compute_descriptor_compatibility(
                feat_i, feat_j, actual_side_s, actual_side_t, 'local',
                self.weights.local_side, self.weights.local_tile
            )
            total_score += self.weights.alpha_local * score

        if self.use_deep:
            score = self._compute_descriptor_compatibility(
                feat_i, feat_j, actual_side_s, actual_side_t, 'deep',
                self.weights.deep_side, self.weights.deep_tile
            )
            total_score += self.weights.alpha_deep * score

        return total_score

    def _compute_descriptor_compatibility(
        self,
        feat_i: PieceFeatures,
        feat_j: PieceFeatures,
        side_s: str,
        side_t: str,
        descriptor_type: str,
        w_side: float,
        w_tile: float
    ) -> float:
        """Compute compatibility for a single descriptor type."""
        # Side-level similarity
        side_feat_i = feat_i.side_features.get(side_s, {}).get(descriptor_type)
        side_feat_j = feat_j.side_features.get(side_t, {}).get(descriptor_type)

        if side_feat_i is not None and side_feat_j is not None:
            side_dist = self._euclidean_distance(side_feat_i, side_feat_j)
            side_sim = self._distance_to_similarity(side_dist)
        else:
            side_sim = 0.0

        # Tile-level similarity
        tile_feat_i = feat_i.tile_features.get(descriptor_type)
        tile_feat_j = feat_j.tile_features.get(descriptor_type)

        if tile_feat_i is not None and tile_feat_j is not None:
            tile_dist = self._euclidean_distance(tile_feat_i, tile_feat_j)
            tile_sim = self._distance_to_similarity(tile_dist)
        else:
            tile_sim = 0.0

        return w_side * side_sim + w_tile * tile_sim

    def _euclidean_distance(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Compute Euclidean distance between feature vectors."""
        return np.linalg.norm(v1 - v2)

    def _cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Compute cosine similarity between feature vectors."""
        norm1 = np.linalg.norm(v1) + 1e-10
        norm2 = np.linalg.norm(v2) + 1e-10
        return np.dot(v1, v2) / (norm1 * norm2)

    def _distance_to_similarity(self, distance: float) -> float:
        """Convert distance to similarity using Gaussian kernel."""
        return np.exp(-distance ** 2 / (2 * self.similarity_sigma ** 2))

    def _get_rotated_side(self, original_side: str, rotation: int) -> str:
        """Get the actual side after rotation."""
        if rotation == 0:
            return original_side

        sides = ['top', 'right', 'bottom', 'left']
        idx = sides.index(original_side)
        shift = rotation // 90
        new_idx = (idx - shift) % 4  # Counter-clockwise for image coordinates
        return sides[new_idx]

    def build_compatibility_matrix(
        self,
        puzzle: Puzzle,
        consider_rotations: bool = True
    ) -> np.ndarray:
        """
        Build full compatibility matrix between all piece-side pairs.

        Args:
            puzzle: Puzzle object
            consider_rotations: Whether to consider all rotation combinations

        Returns:
            Compatibility matrix of shape (N*4*R, N*4*R) where R is number of rotations
        """
        N = puzzle.num_pieces
        rotations = [0, 90, 180, 270] if consider_rotations else [0]
        R = len(rotations)

        # Matrix dimensions: (piece, side, rotation) combinations
        dim = N * 4 * R
        self.compatibility_matrix = np.zeros((dim, dim), dtype=np.float32)

        # Build index mapping
        def get_index(piece_idx: int, side_idx: int, rot_idx: int) -> int:
            return piece_idx * 4 * R + side_idx * R + rot_idx

        for i in range(N):
            for si, side_s in enumerate(self.SIDES):
                for ri, rot_i in enumerate(rotations):
                    for j in range(N):
                        if i == j:
                            continue
                        for sj, side_t in enumerate(self.SIDES):
                            for rj, rot_j in enumerate(rotations):
                                idx_i = get_index(i, si, ri)
                                idx_j = get_index(j, sj, rj)

                                score = self.compute_compatibility(
                                    i, side_s, j, side_t, rot_i, rot_j
                                )
                                self.compatibility_matrix[idx_i, idx_j] = score

        return self.compatibility_matrix

    def get_best_matches(
        self,
        piece_idx: int,
        side: str,
        rotation: int = 0,
        top_k: int = 5
    ) -> List[Tuple[int, str, int, float]]:
        """
        Get best matching pieces for a given piece side.

        Args:
            piece_idx: Piece index
            side: Side of the piece
            rotation: Rotation of the piece
            top_k: Number of matches to return

        Returns:
            List of (piece_idx, side, rotation, score) tuples
        """
        matches = []
        adjacent_side = self.ADJACENT_SIDES[side]

        for other_idx in self.piece_features.keys():
            if other_idx == piece_idx:
                continue

            for rot in [0, 90, 180, 270]:
                score = self.compute_compatibility(
                    piece_idx, side, other_idx, adjacent_side,
                    rotation, rot
                )
                matches.append((other_idx, adjacent_side, rot, score))

        # Sort by score descending
        matches.sort(key=lambda x: -x[3])
        return matches[:top_k]


class LearnedAdjacencyModel(AdjacencyModel):
    """
    Adjacency model with learned weights.

    Uses logistic regression to learn optimal weights from ground truth.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.learned_weights = None
        self.learned_bias = 0.0

    def train_weights(
        self,
        puzzle: Puzzle,
        num_negative_samples: int = 1000
    ):
        """
        Learn weights from ground truth adjacencies.

        Args:
            puzzle: Puzzle with known ground truth
            num_negative_samples: Number of negative examples to sample
        """
        # Extract features if not done
        if not self.piece_features:
            self.extract_features(puzzle)

        # Build training data
        positive_examples = self._get_positive_examples(puzzle)
        negative_examples = self._get_negative_examples(puzzle, num_negative_samples)

        X_pos = np.array([self._get_feature_vector(*ex) for ex in positive_examples])
        X_neg = np.array([self._get_feature_vector(*ex) for ex in negative_examples])

        X = np.vstack([X_pos, X_neg])
        y = np.hstack([np.ones(len(X_pos)), np.zeros(len(X_neg))])

        # Simple logistic regression
        self._fit_logistic_regression(X, y)

    def _get_positive_examples(self, puzzle: Puzzle) -> List[Tuple]:
        """Get ground truth adjacent pairs."""
        P, Q = puzzle.grid_shape
        examples = []

        for k, piece in enumerate(puzzle.pieces):
            r, c = piece.original_position

            # Right neighbor
            if c < Q - 1:
                neighbor_idx = r * Q + (c + 1)
                examples.append((piece.index, 'right', neighbor_idx, 'left', 0, 0))

            # Bottom neighbor
            if r < P - 1:
                neighbor_idx = (r + 1) * Q + c
                examples.append((piece.index, 'bottom', neighbor_idx, 'top', 0, 0))

        return examples

    def _get_negative_examples(self, puzzle: Puzzle, num_samples: int) -> List[Tuple]:
        """Sample non-adjacent pairs as negative examples."""
        P, Q = puzzle.grid_shape
        positive_set = set()

        for k, piece in enumerate(puzzle.pieces):
            r, c = piece.original_position
            if c < Q - 1:
                neighbor_idx = r * Q + (c + 1)
                positive_set.add((piece.index, neighbor_idx))
                positive_set.add((neighbor_idx, piece.index))
            if r < P - 1:
                neighbor_idx = (r + 1) * Q + c
                positive_set.add((piece.index, neighbor_idx))
                positive_set.add((neighbor_idx, piece.index))

        # Sample negative pairs
        examples = []
        indices = list(self.piece_features.keys())
        np.random.seed(42)

        while len(examples) < num_samples:
            i = np.random.choice(indices)
            j = np.random.choice(indices)
            if i != j and (i, j) not in positive_set:
                side_s = np.random.choice(self.SIDES)
                side_t = np.random.choice(self.SIDES)
                rot_i = np.random.choice([0, 90, 180, 270])
                rot_j = np.random.choice([0, 90, 180, 270])
                examples.append((i, side_s, j, side_t, rot_i, rot_j))

        return examples

    def _get_feature_vector(
        self,
        piece_i: int,
        side_s: str,
        piece_j: int,
        side_t: str,
        rot_i: int,
        rot_j: int
    ) -> np.ndarray:
        """Get feature vector for a pair of sides."""
        feat_i = self.piece_features[piece_i]
        feat_j = self.piece_features[piece_j]

        actual_side_s = self._get_rotated_side(side_s, rot_i)
        actual_side_t = self._get_rotated_side(side_t, rot_j)

        features = []

        for desc_type in ['color', 'texture', 'local', 'deep']:
            if desc_type not in feat_i.tile_features:
                continue

            # Side-level similarity
            side_feat_i = feat_i.side_features.get(actual_side_s, {}).get(desc_type)
            side_feat_j = feat_j.side_features.get(actual_side_t, {}).get(desc_type)

            if side_feat_i is not None and side_feat_j is not None:
                side_sim = self._cosine_similarity(side_feat_i, side_feat_j)
            else:
                side_sim = 0.0

            # Tile-level similarity
            tile_feat_i = feat_i.tile_features.get(desc_type)
            tile_feat_j = feat_j.tile_features.get(desc_type)

            if tile_feat_i is not None and tile_feat_j is not None:
                tile_sim = self._cosine_similarity(tile_feat_i, tile_feat_j)
            else:
                tile_sim = 0.0

            features.extend([side_sim, tile_sim])

        return np.array(features, dtype=np.float32)

    def _fit_logistic_regression(self, X: np.ndarray, y: np.ndarray, lr: float = 0.1, epochs: int = 1000):
        """Fit simple logistic regression."""
        n_features = X.shape[1]
        self.learned_weights = np.zeros(n_features)
        self.learned_bias = 0.0

        for _ in range(epochs):
            # Forward pass
            z = X @ self.learned_weights + self.learned_bias
            pred = 1 / (1 + np.exp(-np.clip(z, -500, 500)))

            # Gradient descent
            error = pred - y
            grad_w = (X.T @ error) / len(y)
            grad_b = np.mean(error)

            self.learned_weights -= lr * grad_w
            self.learned_bias -= lr * grad_b

    def compute_learned_score(
        self,
        piece_i: int,
        side_s: str,
        piece_j: int,
        side_t: str,
        rot_i: int = 0,
        rot_j: int = 0
    ) -> float:
        """Compute compatibility using learned weights."""
        if self.learned_weights is None:
            return self.compute_compatibility(piece_i, side_s, piece_j, side_t, rot_i, rot_j)

        features = self._get_feature_vector(piece_i, side_s, piece_j, side_t, rot_i, rot_j)
        z = np.dot(features, self.learned_weights) + self.learned_bias
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
