"""
Evaluation Module

Implements quantitative metrics for assessing reconstruction quality:
- Piece placement accuracy
- Neighbor accuracy
- Rotation accuracy
- Visual similarity metrics
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass

from .puzzle_generator import Puzzle
from .reconstruction import Configuration


@dataclass
class EvaluationMetrics:
    """Container for all evaluation metrics."""
    piece_accuracy: float  # Fraction of correctly placed pieces
    neighbor_accuracy: float  # Fraction of correct neighbor pairs recovered
    rotation_accuracy: float  # Fraction of correctly oriented pieces
    combined_accuracy: float  # Pieces with both correct position and rotation

    # Additional metrics
    num_pieces: int
    num_correct_positions: int
    num_correct_rotations: int
    num_correct_neighbors: int
    total_neighbors: int

    def __str__(self) -> str:
        return (
            f"Evaluation Metrics:\n"
            f"  Piece Placement Accuracy: {self.piece_accuracy:.2%} "
            f"({self.num_correct_positions}/{self.num_pieces})\n"
            f"  Rotation Accuracy: {self.rotation_accuracy:.2%} "
            f"({self.num_correct_rotations}/{self.num_pieces})\n"
            f"  Combined Accuracy: {self.combined_accuracy:.2%}\n"
            f"  Neighbor Accuracy: {self.neighbor_accuracy:.2%} "
            f"({self.num_correct_neighbors}/{self.total_neighbors})"
        )


class Evaluator:
    """
    Evaluates puzzle reconstruction quality against ground truth.
    """

    def __init__(self, puzzle: Puzzle):
        """
        Initialize evaluator.

        Args:
            puzzle: Original puzzle with ground truth
        """
        self.puzzle = puzzle
        self.P, self.Q = puzzle.grid_shape

        # Build ground truth mappings
        self.gt_positions = {}  # piece_index -> (row, col)
        self.gt_rotations = {}  # piece_index -> rotation

        for piece in puzzle.pieces:
            self.gt_positions[piece.index] = piece.original_position
            self.gt_rotations[piece.index] = piece.rotation

        # Compute ground truth neighbors
        self.gt_neighbors = self._compute_ground_truth_neighbors()

    def _compute_ground_truth_neighbors(self) -> set:
        """Compute set of ground truth neighbor pairs."""
        neighbors = set()

        for piece in self.puzzle.pieces:
            r, c = piece.original_position

            # Right neighbor
            if c < self.Q - 1:
                neighbor_idx = r * self.Q + (c + 1)
                neighbors.add((piece.index, neighbor_idx, 'horizontal'))

            # Bottom neighbor
            if r < self.P - 1:
                neighbor_idx = (r + 1) * self.Q + c
                neighbors.add((piece.index, neighbor_idx, 'vertical'))

        return neighbors

    def evaluate(self, config: Configuration) -> EvaluationMetrics:
        """
        Evaluate a reconstruction configuration.

        Args:
            config: Configuration to evaluate

        Returns:
            EvaluationMetrics object with all computed metrics
        """
        num_correct_positions = 0
        num_correct_rotations = 0
        num_correct_combined = 0

        # Build inverse mapping: (row, col) -> piece_index
        config_positions = {pos: idx for pos, idx in config.placement.items()}

        for piece in self.puzzle.pieces:
            piece_idx = piece.index
            gt_pos = self.gt_positions[piece_idx]
            gt_rot = self.gt_rotations[piece_idx]

            # Find where this piece is placed in config
            config_pos = None
            for pos, idx in config.placement.items():
                if idx == piece_idx:
                    config_pos = pos
                    break

            if config_pos is None:
                continue

            # Check position
            position_correct = (config_pos == gt_pos)
            if position_correct:
                num_correct_positions += 1

            # Check rotation
            config_rot = config.orientations.get(piece_idx, 0)
            rotation_correct = (config_rot == gt_rot)
            if rotation_correct:
                num_correct_rotations += 1

            # Combined
            if position_correct and rotation_correct:
                num_correct_combined += 1

        # Evaluate neighbor accuracy
        num_correct_neighbors = 0
        reconstructed_neighbors = self._extract_neighbors(config)

        for gt_pair in self.gt_neighbors:
            piece_i, piece_j, direction = gt_pair

            # Check if this pair is adjacent in the reconstruction
            for recon_pair in reconstructed_neighbors:
                if (recon_pair[0] == piece_i and recon_pair[1] == piece_j and
                    recon_pair[2] == direction):
                    num_correct_neighbors += 1
                    break

        num_pieces = self.puzzle.num_pieces
        total_neighbors = len(self.gt_neighbors)

        return EvaluationMetrics(
            piece_accuracy=num_correct_positions / num_pieces if num_pieces > 0 else 0,
            neighbor_accuracy=num_correct_neighbors / total_neighbors if total_neighbors > 0 else 0,
            rotation_accuracy=num_correct_rotations / num_pieces if num_pieces > 0 else 0,
            combined_accuracy=num_correct_combined / num_pieces if num_pieces > 0 else 0,
            num_pieces=num_pieces,
            num_correct_positions=num_correct_positions,
            num_correct_rotations=num_correct_rotations,
            num_correct_neighbors=num_correct_neighbors,
            total_neighbors=total_neighbors
        )

    def _extract_neighbors(self, config: Configuration) -> set:
        """Extract neighbor pairs from a configuration."""
        neighbors = set()

        for (row, col), piece_idx in config.placement.items():
            # Right neighbor
            if (row, col + 1) in config.placement:
                neighbor_idx = config.placement[(row, col + 1)]
                neighbors.add((piece_idx, neighbor_idx, 'horizontal'))

            # Bottom neighbor
            if (row + 1, col) in config.placement:
                neighbor_idx = config.placement[(row + 1, col)]
                neighbors.add((piece_idx, neighbor_idx, 'vertical'))

        return neighbors

    def compute_visual_similarity(
        self,
        reconstructed: np.ndarray,
        original: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Compute visual similarity metrics between reconstructed and original.

        Args:
            reconstructed: Reconstructed image
            original: Original image (uses puzzle's original if None)

        Returns:
            Dictionary of visual similarity metrics
        """
        if original is None:
            original = self.puzzle.original_image

        # Ensure same shape
        if reconstructed.shape != original.shape:
            # Crop to smaller size
            min_h = min(reconstructed.shape[0], original.shape[0])
            min_w = min(reconstructed.shape[1], original.shape[1])
            reconstructed = reconstructed[:min_h, :min_w]
            original = original[:min_h, :min_w]

        # Convert to float
        recon = reconstructed.astype(np.float64)
        orig = original.astype(np.float64)

        # MSE
        mse = np.mean((recon - orig) ** 2)

        # PSNR
        if mse > 0:
            psnr = 10 * np.log10(255.0 ** 2 / mse)
        else:
            psnr = float('inf')

        # Normalized Cross-Correlation
        recon_norm = recon - np.mean(recon)
        orig_norm = orig - np.mean(orig)
        ncc = np.sum(recon_norm * orig_norm) / (
            np.sqrt(np.sum(recon_norm ** 2)) * np.sqrt(np.sum(orig_norm ** 2)) + 1e-10
        )

        # SSIM (simplified version)
        ssim = self._compute_ssim(recon, orig)

        return {
            'mse': mse,
            'psnr': psnr,
            'ncc': ncc,
            'ssim': ssim
        }

    def _compute_ssim(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        window_size: int = 11
    ) -> float:
        """Compute simplified SSIM."""
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2

        # Convert to grayscale if needed
        if img1.ndim == 3:
            img1 = 0.299 * img1[:, :, 0] + 0.587 * img1[:, :, 1] + 0.114 * img1[:, :, 2]
        if img2.ndim == 3:
            img2 = 0.299 * img2[:, :, 0] + 0.587 * img2[:, :, 1] + 0.114 * img2[:, :, 2]

        mu1 = img1.mean()
        mu2 = img2.mean()
        sigma1_sq = img1.var()
        sigma2_sq = img2.var()
        sigma12 = np.mean((img1 - mu1) * (img2 - mu2))

        ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))

        return ssim

    def get_error_analysis(self, config: Configuration) -> Dict:
        """
        Detailed error analysis of the reconstruction.

        Args:
            config: Configuration to analyze

        Returns:
            Dictionary with error details
        """
        errors = {
            'misplaced_pieces': [],
            'wrong_rotations': [],
            'missing_neighbors': [],
            'false_neighbors': []
        }

        # Analyze each piece
        for piece in self.puzzle.pieces:
            piece_idx = piece.index
            gt_pos = self.gt_positions[piece_idx]
            gt_rot = self.gt_rotations[piece_idx]

            # Find piece in config
            config_pos = None
            for pos, idx in config.placement.items():
                if idx == piece_idx:
                    config_pos = pos
                    break

            if config_pos is None:
                errors['misplaced_pieces'].append({
                    'piece': piece_idx,
                    'expected': gt_pos,
                    'found': None
                })
                continue

            if config_pos != gt_pos:
                errors['misplaced_pieces'].append({
                    'piece': piece_idx,
                    'expected': gt_pos,
                    'found': config_pos
                })

            config_rot = config.orientations.get(piece_idx, 0)
            if config_rot != gt_rot:
                errors['wrong_rotations'].append({
                    'piece': piece_idx,
                    'expected': gt_rot,
                    'found': config_rot
                })

        # Analyze neighbors
        reconstructed_neighbors = self._extract_neighbors(config)

        for gt_pair in self.gt_neighbors:
            found = False
            for recon_pair in reconstructed_neighbors:
                if (recon_pair[0] == gt_pair[0] and
                    recon_pair[1] == gt_pair[1] and
                    recon_pair[2] == gt_pair[2]):
                    found = True
                    break
            if not found:
                errors['missing_neighbors'].append(gt_pair)

        for recon_pair in reconstructed_neighbors:
            found = False
            for gt_pair in self.gt_neighbors:
                if (recon_pair[0] == gt_pair[0] and
                    recon_pair[1] == gt_pair[1] and
                    recon_pair[2] == gt_pair[2]):
                    found = True
                    break
            if not found:
                errors['false_neighbors'].append(recon_pair)

        return errors


def compare_feature_configurations(
    puzzle: Puzzle,
    configs: Dict[str, Configuration]
) -> Dict[str, EvaluationMetrics]:
    """
    Compare multiple reconstruction configurations.

    Args:
        puzzle: Original puzzle
        configs: Dictionary mapping configuration names to configurations

    Returns:
        Dictionary mapping configuration names to their metrics
    """
    evaluator = Evaluator(puzzle)
    results = {}

    for name, config in configs.items():
        metrics = evaluator.evaluate(config)
        results[name] = metrics

    return results
