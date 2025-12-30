"""
Visualization Module

Provides visualization utilities for:
- Displaying puzzle pieces
- Showing original vs reconstructed images
- Highlighting errors and misplacements
- Visualizing feature matches
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont

from .puzzle_generator import Puzzle, PuzzlePiece
from .reconstruction import Configuration
from .evaluation import Evaluator, EvaluationMetrics


class Visualizer:
    """
    Visualization utilities for puzzle reconstruction.
    """

    def __init__(self, puzzle: Puzzle):
        """
        Initialize visualizer.

        Args:
            puzzle: Puzzle to visualize
        """
        self.puzzle = puzzle
        self.P, self.Q = puzzle.grid_shape
        self.piece_h, self.piece_w = puzzle.piece_shape

    def show_puzzle_pieces(
        self,
        pieces: List[PuzzlePiece] = None,
        cols: int = 4,
        add_labels: bool = True
    ) -> np.ndarray:
        """
        Create a grid showing all puzzle pieces.

        Args:
            pieces: List of pieces to show (all if None)
            cols: Number of columns in the grid
            add_labels: Whether to add piece index labels

        Returns:
            Grid image as numpy array
        """
        if pieces is None:
            pieces = self.puzzle.pieces

        N = len(pieces)
        rows = (N + cols - 1) // cols

        # Add padding between pieces
        pad = 2
        cell_h = self.piece_h + pad
        cell_w = self.piece_w + pad

        grid = np.ones((rows * cell_h, cols * cell_w, 3), dtype=np.uint8) * 200

        for i, piece in enumerate(pieces):
            row = i // cols
            col = i % cols

            y_start = row * cell_h
            x_start = col * cell_w

            # Place piece
            h, w = piece.image.shape[:2]
            grid[y_start:y_start + h, x_start:x_start + w] = piece.image

        if add_labels:
            grid = self._add_piece_labels(grid, pieces, cols, cell_h, cell_w)

        return grid

    def _add_piece_labels(
        self,
        grid: np.ndarray,
        pieces: List[PuzzlePiece],
        cols: int,
        cell_h: int,
        cell_w: int
    ) -> np.ndarray:
        """Add index labels to piece grid."""
        img = Image.fromarray(grid)
        draw = ImageDraw.Draw(img)

        for i, piece in enumerate(pieces):
            row = i // cols
            col = i % cols

            y = row * cell_h + 5
            x = col * cell_w + 5

            label = f"{piece.index}"
            draw.text((x, y), label, fill=(255, 0, 0))

        return np.array(img)

    def show_original_vs_reconstructed(
        self,
        config: Configuration,
        reconstructed: np.ndarray = None
    ) -> np.ndarray:
        """
        Create side-by-side comparison of original and reconstructed images.

        Args:
            config: Reconstruction configuration
            reconstructed: Reconstructed image (computed if None)

        Returns:
            Combined image showing original and reconstructed
        """
        original = self.puzzle.original_image

        if reconstructed is None:
            from .reconstruction import PuzzleReconstructor
            # Create dummy reconstructor just for image reconstruction
            reconstructed = self._reconstruct_image(config)

        # Add padding between images
        pad = 10
        H, W, C = original.shape
        combined = np.ones((H, 2 * W + pad, C), dtype=np.uint8) * 200

        combined[:, :W] = original
        combined[:, W + pad:] = reconstructed

        # Add labels
        combined = self._add_comparison_labels(combined, W)

        return combined

    def _reconstruct_image(self, config: Configuration) -> np.ndarray:
        """Reconstruct image from configuration."""
        h, w = self.piece_h, self.piece_w
        C = self.puzzle.original_image.shape[2]

        reconstructed = np.zeros((self.P * h, self.Q * w, C), dtype=np.uint8)

        pieces_dict = {p.index: p for p in self.puzzle.pieces}

        for (row, col), piece_idx in config.placement.items():
            piece = pieces_dict[piece_idx]
            rotation = config.orientations.get(piece_idx, 0)

            img = piece.image.copy()

            # Undo original rotation
            if piece.rotation != 0:
                restore_rot = (360 - piece.rotation) % 360
                img = np.rot90(img, k=restore_rot // 90)

            # Apply config rotation
            if rotation != 0:
                img = np.rot90(img, k=rotation // 90)

            y_start = row * h
            x_start = col * w
            reconstructed[y_start:y_start + h, x_start:x_start + w] = img

        return reconstructed

    def _add_comparison_labels(self, image: np.ndarray, split_x: int) -> np.ndarray:
        """Add 'Original' and 'Reconstructed' labels."""
        img = Image.fromarray(image)
        draw = ImageDraw.Draw(img)

        draw.text((10, 10), "Original", fill=(0, 0, 0))
        draw.text((split_x + 20, 10), "Reconstructed", fill=(0, 0, 0))

        return np.array(img)

    def highlight_errors(
        self,
        config: Configuration,
        evaluator: Evaluator = None
    ) -> np.ndarray:
        """
        Create visualization highlighting reconstruction errors.

        Args:
            config: Reconstruction configuration
            evaluator: Evaluator instance (created if None)

        Returns:
            Reconstructed image with errors highlighted
        """
        if evaluator is None:
            evaluator = Evaluator(self.puzzle)

        errors = evaluator.get_error_analysis(config)
        reconstructed = self._reconstruct_image(config)

        # Convert to PIL for drawing
        img = Image.fromarray(reconstructed)
        draw = ImageDraw.Draw(img)

        h, w = self.piece_h, self.piece_w

        # Highlight misplaced pieces in red
        for error in errors['misplaced_pieces']:
            if error['found'] is not None:
                row, col = error['found']
                x1 = col * w
                y1 = row * h
                x2 = x1 + w - 1
                y2 = y1 + h - 1
                draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)

        # Highlight wrong rotations in orange
        for error in errors['wrong_rotations']:
            piece_idx = error['piece']
            # Find position
            for (row, col), idx in config.placement.items():
                if idx == piece_idx:
                    x1 = col * w + 3
                    y1 = row * h + 3
                    x2 = x1 + w - 7
                    y2 = y1 + h - 7
                    draw.rectangle([x1, y1, x2, y2], outline=(255, 165, 0), width=2)
                    break

        return np.array(img)

    def show_grid_with_indices(self, config: Configuration) -> np.ndarray:
        """
        Show reconstructed puzzle with piece indices overlaid.

        Args:
            config: Reconstruction configuration

        Returns:
            Image with piece indices shown
        """
        reconstructed = self._reconstruct_image(config)
        img = Image.fromarray(reconstructed)
        draw = ImageDraw.Draw(img)

        h, w = self.piece_h, self.piece_w

        for (row, col), piece_idx in config.placement.items():
            x = col * w + w // 2 - 10
            y = row * h + h // 2 - 10

            # Draw background for visibility
            bbox = [x - 2, y - 2, x + 20, y + 15]
            draw.rectangle(bbox, fill=(255, 255, 255, 200))

            # Draw index
            draw.text((x, y), str(piece_idx), fill=(0, 0, 0))

        return np.array(img)

    def create_progress_animation(
        self,
        configurations: List[Configuration]
    ) -> List[np.ndarray]:
        """
        Create animation frames showing reconstruction progress.

        Args:
            configurations: List of configurations at different stages

        Returns:
            List of frames as numpy arrays
        """
        frames = []

        for config in configurations:
            frame = self._reconstruct_image(config)
            frames.append(frame)

        return frames

    def save_image(self, image: np.ndarray, path: str):
        """
        Save numpy image to file.

        Args:
            image: Image array
            path: Output file path
        """
        img = Image.fromarray(image.astype(np.uint8))
        img.save(path)

    def create_summary_figure(
        self,
        config: Configuration,
        metrics: EvaluationMetrics
    ) -> np.ndarray:
        """
        Create summary figure with original, reconstructed, and metrics.

        Args:
            config: Reconstruction configuration
            metrics: Evaluation metrics

        Returns:
            Summary figure as numpy array
        """
        original = self.puzzle.original_image
        reconstructed = self._reconstruct_image(config)

        H, W, C = original.shape

        # Create figure with extra space for metrics
        fig_h = H + 100
        fig_w = 2 * W + 30
        figure = np.ones((fig_h, fig_w, C), dtype=np.uint8) * 255

        # Place images
        figure[50:50+H, 10:10+W] = original
        figure[50:50+H, W+20:2*W+20] = reconstructed

        # Add text using PIL
        img = Image.fromarray(figure)
        draw = ImageDraw.Draw(img)

        # Labels
        draw.text((10, 10), "Original", fill=(0, 0, 0))
        draw.text((W + 20, 10), "Reconstructed", fill=(0, 0, 0))

        # Metrics
        metrics_y = H + 55
        draw.text((10, metrics_y), f"Piece Accuracy: {metrics.piece_accuracy:.1%}", fill=(0, 0, 0))
        draw.text((200, metrics_y), f"Rotation Accuracy: {metrics.rotation_accuracy:.1%}", fill=(0, 0, 0))
        draw.text((400, metrics_y), f"Neighbor Accuracy: {metrics.neighbor_accuracy:.1%}", fill=(0, 0, 0))

        return np.array(img)


def quick_visualize(
    puzzle: Puzzle,
    config: Configuration,
    output_path: str = None
) -> np.ndarray:
    """
    Quick visualization helper function.

    Args:
        puzzle: Original puzzle
        config: Reconstruction configuration
        output_path: Optional path to save the visualization

    Returns:
        Comparison image
    """
    visualizer = Visualizer(puzzle)
    comparison = visualizer.show_original_vs_reconstructed(config)

    if output_path:
        visualizer.save_image(comparison, output_path)

    return comparison
