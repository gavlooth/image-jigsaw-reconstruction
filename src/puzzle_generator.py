"""
Puzzle Generator Module

Handles image segmentation into tiles, shuffling, and rotation of pieces.
"""

import numpy as np
from typing import Tuple, List, Optional, Dict
from dataclasses import dataclass
from PIL import Image


@dataclass
class PuzzlePiece:
    """Represents a single puzzle piece."""
    index: int  # Original index in the grid
    image: np.ndarray  # The piece image data (h x w x C)
    original_position: Tuple[int, int]  # (row, col) in original grid
    rotation: int  # Applied rotation in degrees (0, 90, 180, 270)

    @property
    def height(self) -> int:
        return self.image.shape[0]

    @property
    def width(self) -> int:
        return self.image.shape[1]


@dataclass
class Puzzle:
    """Represents a complete puzzle with all pieces and ground truth."""
    pieces: List[PuzzlePiece]
    grid_shape: Tuple[int, int]  # (P, Q) - rows x cols
    piece_shape: Tuple[int, int]  # (h, w) - height x width of each piece
    original_image: np.ndarray
    shuffled_indices: np.ndarray  # Permutation applied
    rotations: np.ndarray  # Rotation applied to each piece

    @property
    def num_pieces(self) -> int:
        return len(self.pieces)

    def get_piece_by_original_index(self, idx: int) -> PuzzlePiece:
        """Get piece by its original grid index."""
        for piece in self.pieces:
            if piece.index == idx:
                return piece
        raise ValueError(f"No piece with original index {idx}")


class PuzzleGenerator:
    """
    Generates puzzle from an image by segmentation, shuffling, and optional rotation.

    Given an image I of size H x W, divides it into P x Q tiles of size h x w each,
    where h = H/P and w = W/Q.
    """

    def __init__(
        self,
        grid_rows: int = 4,
        grid_cols: int = 4,
        allow_rotation: bool = True,
        seed: Optional[int] = None
    ):
        """
        Initialize the puzzle generator.

        Args:
            grid_rows: Number of rows P in the puzzle grid
            grid_cols: Number of columns Q in the puzzle grid
            allow_rotation: Whether to apply random rotations to pieces
            seed: Random seed for reproducibility
        """
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.allow_rotation = allow_rotation
        self.rng = np.random.default_rng(seed)

    def generate(self, image: np.ndarray) -> Puzzle:
        """
        Generate a puzzle from an image.

        Args:
            image: Input image as numpy array (H x W x C) or (H x W)

        Returns:
            Puzzle object containing shuffled and rotated pieces
        """
        # Ensure image is 3D
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)

        H, W, C = image.shape
        P, Q = self.grid_rows, self.grid_cols

        # Compute tile dimensions
        h = H // P
        w = W // Q

        # Crop image to fit exact tile grid
        image = image[:h * P, :w * Q, :]

        # Segment image into tiles
        tiles = self._segment_image(image, P, Q, h, w)

        # Generate shuffling permutation
        N = P * Q
        shuffled_indices = self.rng.permutation(N)

        # Generate rotations
        if self.allow_rotation:
            rotations = self.rng.choice([0, 90, 180, 270], size=N)
        else:
            rotations = np.zeros(N, dtype=int)

        # Create puzzle pieces
        pieces = []
        for k in range(N):
            original_idx = shuffled_indices[k]
            r, c = divmod(original_idx, Q)
            tile = tiles[original_idx].copy()
            rotation = rotations[k]

            # Apply rotation
            if rotation != 0:
                tile = self._rotate_image(tile, rotation)

            piece = PuzzlePiece(
                index=original_idx,
                image=tile,
                original_position=(r, c),
                rotation=rotation
            )
            pieces.append(piece)

        return Puzzle(
            pieces=pieces,
            grid_shape=(P, Q),
            piece_shape=(h, w),
            original_image=image,
            shuffled_indices=shuffled_indices,
            rotations=rotations
        )

    def _segment_image(
        self,
        image: np.ndarray,
        P: int,
        Q: int,
        h: int,
        w: int
    ) -> List[np.ndarray]:
        """Segment image into P*Q tiles of size h x w."""
        tiles = []
        for r in range(P):
            for c in range(Q):
                y_start = r * h
                x_start = c * w
                tile = image[y_start:y_start + h, x_start:x_start + w, :].copy()
                tiles.append(tile)
        return tiles

    def _rotate_image(self, image: np.ndarray, degrees: int) -> np.ndarray:
        """Rotate image by specified degrees (0, 90, 180, 270)."""
        k = degrees // 90
        return np.rot90(image, k=k)

    @staticmethod
    def load_image(path: str) -> np.ndarray:
        """Load an image from file path."""
        img = Image.open(path).convert('RGB')
        return np.array(img)

    @staticmethod
    def get_inverse_rotation(rotation: int) -> int:
        """Get the rotation needed to restore original orientation."""
        return (360 - rotation) % 360


class BorderStrip:
    """
    Extracts border strips from puzzle pieces for side-level feature computation.
    """

    SIDES = ['top', 'right', 'bottom', 'left']
    # Mapping to cardinal directions
    SIDE_MAP = {'top': 'N', 'right': 'E', 'bottom': 'S', 'left': 'W'}

    def __init__(self, border_width: int = 10):
        """
        Initialize border strip extractor.

        Args:
            border_width: Width of border strip in pixels (w_b parameter)
        """
        self.border_width = border_width

    def extract(self, piece: PuzzlePiece) -> Dict[str, np.ndarray]:
        """
        Extract border strips from all four sides of a piece.

        Args:
            piece: PuzzlePiece to extract borders from

        Returns:
            Dictionary mapping side names to border strip arrays
        """
        return self.extract_from_image(piece.image)

    def extract_from_image(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract border strips from an image array.

        Args:
            image: Image array (h x w x C)

        Returns:
            Dictionary mapping side names to border strip arrays
        """
        h, w = image.shape[:2]
        wb = min(self.border_width, h // 2, w // 2)

        borders = {
            'top': image[:wb, :, :].copy(),      # Top wb rows
            'bottom': image[-wb:, :, :].copy(),  # Bottom wb rows
            'left': image[:, :wb, :].copy(),     # Left wb columns
            'right': image[:, -wb:, :].copy()    # Right wb columns
        }

        return borders

    @staticmethod
    def get_adjacent_sides() -> Dict[str, str]:
        """
        Get mapping of which sides are adjacent when two pieces touch.

        If piece A's right side touches piece B, then B's left side is adjacent.
        """
        return {
            'right': 'left',
            'left': 'right',
            'top': 'bottom',
            'bottom': 'top'
        }

    @staticmethod
    def get_side_after_rotation(original_side: str, rotation: int) -> str:
        """
        Get which side a given original side becomes after rotation.

        Args:
            original_side: Original side name ('top', 'right', 'bottom', 'left')
            rotation: Rotation in degrees (0, 90, 180, 270)

        Returns:
            New side name after rotation
        """
        sides = ['top', 'right', 'bottom', 'left']
        idx = sides.index(original_side)
        # Rotation by 90 degrees clockwise moves sides: top->right, right->bottom, etc.
        shift = rotation // 90
        new_idx = (idx + shift) % 4
        return sides[new_idx]
