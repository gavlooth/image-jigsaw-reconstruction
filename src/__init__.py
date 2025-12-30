"""
Image Jigsaw Reconstruction - A complete pipeline for reconstructing images from shuffled pieces.

This package implements:
- Puzzle generation with shuffling and rotation
- Classical feature extraction (color, texture, local descriptors)
- Deep CNN-based feature extraction
- Adjacency modeling with compatibility scores
- Global reconstruction algorithms
- Evaluation metrics and visualization
"""

from .puzzle_generator import PuzzleGenerator
from .adjacency import AdjacencyModel
from .reconstruction import PuzzleReconstructor
from .evaluation import Evaluator
from .visualization import Visualizer

__version__ = "1.0.0"
__all__ = [
    "PuzzleGenerator",
    "AdjacencyModel",
    "PuzzleReconstructor",
    "Evaluator",
    "Visualizer",
]
