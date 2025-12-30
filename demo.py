#!/usr/bin/env python3
"""
Interactive Demo for Image Jigsaw Reconstruction

This demo provides a simple interactive interface to:
1. Load an image and generate a puzzle
2. Configure feature extraction methods
3. Run reconstruction
4. View and compare results
"""

import argparse
import sys
import os
from pathlib import Path

import numpy as np
from PIL import Image

from src.puzzle_generator import PuzzleGenerator, Puzzle
from src.adjacency import AdjacencyModel, DescriptorWeights
from src.reconstruction import PuzzleReconstructor, ReconstructionMethod, Configuration
from src.evaluation import Evaluator, EvaluationMetrics
from src.visualization import Visualizer, quick_visualize


def create_sample_image(size: tuple = (400, 400)) -> np.ndarray:
    """Create a sample image for testing if no image is provided."""
    H, W = size
    img = np.zeros((H, W, 3), dtype=np.uint8)

    # Create a gradient pattern with shapes
    for y in range(H):
        for x in range(W):
            # Background gradient
            img[y, x, 0] = int(255 * x / W)  # Red gradient
            img[y, x, 1] = int(255 * y / H)  # Green gradient
            img[y, x, 2] = 100

    # Add some shapes for texture
    # Circle
    cy, cx, r = H // 4, W // 4, min(H, W) // 8
    for y in range(H):
        for x in range(W):
            if (x - cx)**2 + (y - cy)**2 < r**2:
                img[y, x] = [200, 50, 50]

    # Rectangle
    img[H//2:3*H//4, W//2:3*W//4] = [50, 200, 50]

    # Triangle (filled)
    for y in range(H//4, H//2):
        x_start = W//2 + (y - H//4)
        x_end = W - (y - H//4)
        if x_start < x_end and x_start < W and x_end > 0:
            img[y, max(0, x_start):min(W, x_end)] = [50, 50, 200]

    return img


def run_interactive_demo():
    """Run interactive command-line demo."""
    print("=" * 60)
    print("Image Jigsaw Reconstruction - Interactive Demo")
    print("=" * 60)
    print()

    # Get image
    print("1. IMAGE SELECTION")
    print("-" * 40)
    image_path = input("Enter image path (or press Enter for sample image): ").strip()

    if image_path and os.path.exists(image_path):
        image = np.array(Image.open(image_path).convert('RGB'))
        print(f"   Loaded image: {image_path}")
        print(f"   Size: {image.shape[1]}x{image.shape[0]} pixels")
    else:
        print("   Using sample gradient image...")
        image = create_sample_image((400, 400))

    # Get grid size
    print()
    print("2. PUZZLE CONFIGURATION")
    print("-" * 40)

    grid_str = input("Enter grid size (e.g., '4x4', default=4x4): ").strip() or "4x4"
    try:
        parts = grid_str.lower().split('x')
        grid_rows = int(parts[0])
        grid_cols = int(parts[1]) if len(parts) > 1 else grid_rows
    except:
        grid_rows, grid_cols = 4, 4
        print("   Invalid format, using 4x4")

    print(f"   Grid: {grid_rows} rows x {grid_cols} columns")
    print(f"   Total pieces: {grid_rows * grid_cols}")

    # Rotation option
    rotation_str = input("Allow piece rotation? (y/n, default=y): ").strip().lower()
    allow_rotation = rotation_str != 'n'
    print(f"   Rotation: {'Enabled' if allow_rotation else 'Disabled'}")

    # Generate puzzle
    print()
    print("3. GENERATING PUZZLE")
    print("-" * 40)

    generator = PuzzleGenerator(
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        allow_rotation=allow_rotation,
        seed=42
    )

    puzzle = generator.generate(image)
    print(f"   Generated {puzzle.num_pieces} puzzle pieces")
    print(f"   Piece size: {puzzle.piece_shape[1]}x{puzzle.piece_shape[0]} pixels")

    # Feature configuration
    print()
    print("4. FEATURE EXTRACTION CONFIGURATION")
    print("-" * 40)
    print("   Available features:")
    print("   [1] Color histograms (fast, reliable)")
    print("   [2] Texture filters (medium, good for patterns)")
    print("   [3] Local interest points (slow, good for details)")
    print("   [4] Deep CNN features (requires PyTorch, powerful)")
    print()

    features_str = input("Select features (comma-separated, e.g., '1,2,4', default=1,2): ").strip()
    if not features_str:
        features_str = "1,2"

    use_color = '1' in features_str
    use_texture = '2' in features_str
    use_local = '3' in features_str
    use_deep = '4' in features_str

    print(f"   Using: ", end="")
    enabled = []
    if use_color: enabled.append("Color")
    if use_texture: enabled.append("Texture")
    if use_local: enabled.append("Local")
    if use_deep: enabled.append("Deep CNN")
    print(", ".join(enabled) if enabled else "None (will use default)")

    # Initialize adjacency model
    print()
    print("5. EXTRACTING FEATURES")
    print("-" * 40)

    adjacency_model = AdjacencyModel(
        use_color=use_color or (not any([use_color, use_texture, use_local, use_deep])),
        use_texture=use_texture,
        use_local=use_local,
        use_deep=use_deep,
        border_width=max(5, puzzle.piece_shape[0] // 10)
    )

    print("   Extracting features from all pieces...")
    adjacency_model.extract_features(puzzle)
    print("   Feature extraction complete!")

    # Reconstruction method
    print()
    print("6. RECONSTRUCTION METHOD")
    print("-" * 40)
    print("   [1] Greedy (fast)")
    print("   [2] Local Search (better quality)")
    print("   [3] Simulated Annealing (best quality, slow)")
    print("   [4] Beam Search (good balance)")

    method_str = input("Select method (1-4, default=2): ").strip() or "2"

    method_map = {
        '1': ReconstructionMethod.GREEDY,
        '2': ReconstructionMethod.LOCAL_SEARCH,
        '3': ReconstructionMethod.SIMULATED_ANNEALING,
        '4': ReconstructionMethod.BEAM_SEARCH
    }
    method = method_map.get(method_str, ReconstructionMethod.LOCAL_SEARCH)
    print(f"   Selected: {method.value}")

    # Run reconstruction
    print()
    print("7. RUNNING RECONSTRUCTION")
    print("-" * 40)

    reconstructor = PuzzleReconstructor(
        adjacency_model=adjacency_model,
        puzzle=puzzle,
        allow_rotation=allow_rotation
    )

    print("   Solving puzzle...")
    config = reconstructor.reconstruct(method=method)
    print("   Reconstruction complete!")

    # Evaluate results
    print()
    print("8. EVALUATION RESULTS")
    print("-" * 40)

    evaluator = Evaluator(puzzle)
    metrics = evaluator.evaluate(config)
    print(metrics)

    # Visual comparison
    print()
    print("9. SAVING RESULTS")
    print("-" * 40)

    visualizer = Visualizer(puzzle)
    reconstructed_image = reconstructor.reconstruct_image(config)

    # Save outputs
    output_dir = Path("demo_output")
    output_dir.mkdir(exist_ok=True)

    # Save comparison
    comparison = visualizer.show_original_vs_reconstructed(config, reconstructed_image)
    visualizer.save_image(comparison, str(output_dir / "comparison.png"))
    print(f"   Saved: {output_dir}/comparison.png")

    # Save with errors highlighted
    error_img = visualizer.highlight_errors(config, evaluator)
    visualizer.save_image(error_img, str(output_dir / "errors.png"))
    print(f"   Saved: {output_dir}/errors.png")

    # Save summary
    summary = visualizer.create_summary_figure(config, metrics)
    visualizer.save_image(summary, str(output_dir / "summary.png"))
    print(f"   Saved: {output_dir}/summary.png")

    # Save piece grid
    piece_grid = visualizer.show_puzzle_pieces()
    visualizer.save_image(piece_grid, str(output_dir / "pieces.png"))
    print(f"   Saved: {output_dir}/pieces.png")

    print()
    print("=" * 60)
    print("Demo complete! Check the 'demo_output' folder for results.")
    print("=" * 60)


def run_batch_experiment(
    image_path: str,
    grid_sizes: list = [(3, 3), (4, 4), (5, 5)],
    output_dir: str = "experiment_results"
):
    """
    Run batch experiments with different configurations.

    Args:
        image_path: Path to input image
        grid_sizes: List of (rows, cols) grid sizes to test
        output_dir: Directory for output files
    """
    print("Running Batch Experiment")
    print("=" * 60)

    # Load image
    if os.path.exists(image_path):
        image = np.array(Image.open(image_path).convert('RGB'))
    else:
        print(f"Image not found: {image_path}")
        image = create_sample_image()

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    results = []

    for grid_rows, grid_cols in grid_sizes:
        print(f"\nTesting {grid_rows}x{grid_cols} grid...")

        # Generate puzzle
        generator = PuzzleGenerator(
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            allow_rotation=True,
            seed=42
        )
        puzzle = generator.generate(image)

        # Test different feature combinations
        feature_configs = [
            ("color_only", True, False, False, False),
            ("color_texture", True, True, False, False),
            ("all_classical", True, True, True, False),
        ]

        for config_name, use_color, use_texture, use_local, use_deep in feature_configs:
            print(f"  - {config_name}...", end=" ")

            # Initialize and extract features
            adjacency_model = AdjacencyModel(
                use_color=use_color,
                use_texture=use_texture,
                use_local=use_local,
                use_deep=use_deep,
                border_width=max(5, puzzle.piece_shape[0] // 10)
            )
            adjacency_model.extract_features(puzzle)

            # Reconstruct
            reconstructor = PuzzleReconstructor(
                adjacency_model=adjacency_model,
                puzzle=puzzle,
                allow_rotation=True
            )
            config = reconstructor.reconstruct(method=ReconstructionMethod.LOCAL_SEARCH)

            # Evaluate
            evaluator = Evaluator(puzzle)
            metrics = evaluator.evaluate(config)

            results.append({
                'grid': f"{grid_rows}x{grid_cols}",
                'features': config_name,
                'piece_acc': metrics.piece_accuracy,
                'rotation_acc': metrics.rotation_accuracy,
                'neighbor_acc': metrics.neighbor_accuracy
            })

            print(f"Piece: {metrics.piece_accuracy:.1%}, Neighbor: {metrics.neighbor_accuracy:.1%}")

    # Print summary
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    print(f"{'Grid':<8} {'Features':<15} {'Piece':<10} {'Rotation':<10} {'Neighbor':<10}")
    print("-" * 60)

    for r in results:
        print(f"{r['grid']:<8} {r['features']:<15} {r['piece_acc']:<10.1%} {r['rotation_acc']:<10.1%} {r['neighbor_acc']:<10.1%}")


def main():
    """Main entry point for demo."""
    parser = argparse.ArgumentParser(
        description="Image Jigsaw Reconstruction Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python demo.py                    # Interactive demo with sample image
  python demo.py -i image.jpg       # Interactive demo with custom image
  python demo.py --batch -i img.jpg # Batch experiment mode
        """
    )

    parser.add_argument('-i', '--image', type=str, help='Input image path')
    parser.add_argument('--batch', action='store_true', help='Run batch experiments')
    parser.add_argument('--grid', type=str, default='4x4', help='Grid size (e.g., 4x4)')
    parser.add_argument('--no-rotation', action='store_true', help='Disable piece rotation')
    parser.add_argument('-o', '--output', type=str, default='demo_output', help='Output directory')

    args = parser.parse_args()

    if args.batch:
        run_batch_experiment(
            image_path=args.image or "",
            output_dir=args.output
        )
    else:
        run_interactive_demo()


if __name__ == "__main__":
    main()
