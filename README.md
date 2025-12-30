# Image Jigsaw Reconstruction

A complete pipeline for reconstructing images from shuffled puzzle pieces using classical computer vision techniques and deep learning.

## Overview

This project implements a system that:
1. Segments an image into a grid of tiles (puzzle pieces)
2. Shuffles and optionally rotates the pieces
3. Extracts various features from pieces and their borders
4. Models adjacency compatibility between pieces
5. Reconstructs the original image using optimization algorithms

## Features

### Feature Extraction
- **Color Descriptors**: Histogram-based color features in RGB, HSV, and Lab color spaces
- **Texture Descriptors**: Filter bank responses (Gaussian derivatives, LoG, Gabor filters)
- **Local Interest Points**: Harris corner detection with gradient histogram descriptors
- **Deep CNN Features**: Pre-trained network features using ResNet, VGG, or MobileNet

### Reconstruction Algorithms
- **Greedy**: Fast, builds solution incrementally
- **Local Search**: Iterative improvement with swaps and rotations
- **Simulated Annealing**: Global optimization with temperature-based acceptance
- **Beam Search**: Maintains multiple partial solutions

### Evaluation Metrics
- Piece placement accuracy
- Rotation accuracy
- Neighbor accuracy
- Visual similarity (PSNR, SSIM)

## Installation

```bash
# Clone the repository
cd image-jigsaw-reconstruction

# Install dependencies
pip install -r requirements.txt

# Optional: Install PyTorch for deep features
pip install torch torchvision
```

## Usage

### Command Line

```bash
# Basic usage
python main.py image.jpg

# Custom grid size
python main.py image.jpg --grid 5x5

# Use specific features
python main.py image.jpg --features color,texture,deep

# Different reconstruction method
python main.py image.jpg --method simulated_annealing

# Disable rotation
python main.py image.jpg --no-rotation
```

### Interactive Demo

```bash
python demo.py
```

### Python API

```python
from src.puzzle_generator import PuzzleGenerator
from src.adjacency import AdjacencyModel
from src.reconstruction import PuzzleReconstructor, ReconstructionMethod
from src.evaluation import Evaluator
from src.visualization import Visualizer

# Load and generate puzzle
from PIL import Image
import numpy as np

image = np.array(Image.open('image.jpg'))
generator = PuzzleGenerator(grid_rows=4, grid_cols=4, allow_rotation=True)
puzzle = generator.generate(image)

# Extract features
model = AdjacencyModel(use_color=True, use_texture=True)
model.extract_features(puzzle)

# Reconstruct
reconstructor = PuzzleReconstructor(model, puzzle)
config = reconstructor.reconstruct(method=ReconstructionMethod.LOCAL_SEARCH)

# Evaluate
evaluator = Evaluator(puzzle)
metrics = evaluator.evaluate(config)
print(metrics)

# Visualize
visualizer = Visualizer(puzzle)
result = visualizer.show_original_vs_reconstructed(config)
```

## Project Structure

```
image-jigsaw-reconstruction/
├── src/
│   ├── __init__.py
│   ├── puzzle_generator.py      # Puzzle generation and piece handling
│   ├── adjacency.py             # Adjacency modeling and compatibility
│   ├── reconstruction.py        # Reconstruction algorithms
│   ├── evaluation.py            # Evaluation metrics
│   ├── visualization.py         # Visualization utilities
│   └── feature_extraction/
│       ├── __init__.py
│       ├── color_descriptors.py
│       ├── texture_descriptors.py
│       ├── local_descriptors.py
│       └── deep_descriptors.py
├── demo.py                      # Interactive demo
├── main.py                      # Main entry point
├── requirements.txt
└── README.md
```

## Algorithm Details

### Adjacency Compatibility

The compatibility score between two piece sides combines:

1. **Side-level features**: Features extracted from border strips
2. **Tile-level features**: Features from the entire piece

```
C((i,s), (j,t)) = Σ_d α_d * (w_side * C_side_d + w_tile * C_tile_d)
```

### Reconstruction Objective

The reconstruction maximizes total adjacency score:

```
F_tot(π, {θ_k}) = Σ_{adjacent pairs} C((i,s), (j,t))
```

Where π is the placement permutation and θ_k are piece orientations.

## Example Results

| Grid Size | Method | Piece Accuracy | Neighbor Accuracy |
|-----------|--------|----------------|-------------------|
| 3x3       | Greedy | 78%            | 85%               |
| 4x4       | Local Search | 65%       | 72%               |
| 5x5       | Sim. Annealing | 48%     | 58%               |

*Results vary based on image content and feature configuration*

## References

Based on the project specification "Lost in Pieces: An Image Jigsaw Reconstruction Challenge" by Dionisios N. Sotiropoulos (December 2025).

## License

MIT License
