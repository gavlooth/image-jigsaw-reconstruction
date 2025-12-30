#!/usr/bin/env python3
"""
Image Jigsaw Reconstruction - Main Entry Point

A complete pipeline for reconstructing images from shuffled puzzle pieces using:
- Classical feature extraction (color histograms, texture, local descriptors)
- Deep CNN features
- Adjacency modeling with compatibility scores
- Global optimization algorithms
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from src.puzzle_generator import PuzzleGenerator
from src.adjacency import AdjacencyModel, DescriptorWeights
from src.reconstruction import PuzzleReconstructor, ReconstructionMethod
from src.evaluation import Evaluator
from src.visualization import Visualizer


def load_image(path: str) -> np.ndarray:
    """Load image from file path."""
    img = Image.open(path).convert('RGB')
    return np.array(img)


def reconstruct_puzzle(
    image_path: str,
    grid_rows: int = 4,
    grid_cols: int = 4,
    allow_rotation: bool = True,
    use_color: bool = True,
    use_texture: bool = True,
    use_local: bool = False,
    use_deep: bool = False,
    method: str = "local_search",
    output_dir: str = "output",
    seed: int = 42,
    verbose: bool = True
) -> dict:
    """
    Run complete puzzle reconstruction pipeline.

    Args:
        image_path: Path to input image
        grid_rows: Number of grid rows
        grid_cols: Number of grid columns
        allow_rotation: Whether to allow piece rotation
        use_color: Use color descriptors
        use_texture: Use texture descriptors
        use_local: Use local interest point descriptors
        use_deep: Use deep CNN descriptors
        method: Reconstruction method (greedy, local_search, simulated_annealing, beam_search)
        output_dir: Output directory for results
        seed: Random seed for reproducibility
        verbose: Print progress information

    Returns:
        Dictionary with results and metrics
    """
    results = {}
    start_time = time.time()

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load image
    if verbose:
        print(f"Loading image: {image_path}")
    image = load_image(image_path)
    results['image_shape'] = image.shape

    # Generate puzzle
    if verbose:
        print(f"Generating {grid_rows}x{grid_cols} puzzle...")
    generator = PuzzleGenerator(
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        allow_rotation=allow_rotation,
        seed=seed
    )
    puzzle = generator.generate(image)
    results['num_pieces'] = puzzle.num_pieces
    results['piece_shape'] = puzzle.piece_shape

    # Extract features
    if verbose:
        print("Extracting features...")
        features_used = []
        if use_color: features_used.append("color")
        if use_texture: features_used.append("texture")
        if use_local: features_used.append("local")
        if use_deep: features_used.append("deep")
        print(f"  Features: {', '.join(features_used)}")

    adjacency_model = AdjacencyModel(
        use_color=use_color,
        use_texture=use_texture,
        use_local=use_local,
        use_deep=use_deep,
        border_width=max(5, puzzle.piece_shape[0] // 10)
    )

    feature_start = time.time()
    adjacency_model.extract_features(puzzle)
    results['feature_extraction_time'] = time.time() - feature_start

    # Reconstruct
    if verbose:
        print(f"Reconstructing with {method} method...")

    method_enum = {
        'greedy': ReconstructionMethod.GREEDY,
        'local_search': ReconstructionMethod.LOCAL_SEARCH,
        'simulated_annealing': ReconstructionMethod.SIMULATED_ANNEALING,
        'beam_search': ReconstructionMethod.BEAM_SEARCH
    }.get(method, ReconstructionMethod.LOCAL_SEARCH)

    reconstructor = PuzzleReconstructor(
        adjacency_model=adjacency_model,
        puzzle=puzzle,
        allow_rotation=allow_rotation
    )

    recon_start = time.time()
    config = reconstructor.reconstruct(method=method_enum)
    results['reconstruction_time'] = time.time() - recon_start

    # Evaluate
    if verbose:
        print("Evaluating results...")

    evaluator = Evaluator(puzzle)
    metrics = evaluator.evaluate(config)

    results['piece_accuracy'] = metrics.piece_accuracy
    results['rotation_accuracy'] = metrics.rotation_accuracy
    results['neighbor_accuracy'] = metrics.neighbor_accuracy
    results['combined_accuracy'] = metrics.combined_accuracy

    # Generate visualizations
    if verbose:
        print("Generating visualizations...")

    visualizer = Visualizer(puzzle)
    reconstructed_image = reconstructor.reconstruct_image(config)

    # Save outputs
    visualizer.save_image(reconstructed_image, str(output_path / "reconstructed.png"))

    comparison = visualizer.show_original_vs_reconstructed(config, reconstructed_image)
    visualizer.save_image(comparison, str(output_path / "comparison.png"))

    error_img = visualizer.highlight_errors(config, evaluator)
    visualizer.save_image(error_img, str(output_path / "errors.png"))

    summary = visualizer.create_summary_figure(config, metrics)
    visualizer.save_image(summary, str(output_path / "summary.png"))

    # Compute visual similarity
    visual_metrics = evaluator.compute_visual_similarity(reconstructed_image)
    results['mse'] = visual_metrics['mse']
    results['psnr'] = visual_metrics['psnr']
    results['ssim'] = visual_metrics['ssim']

    results['total_time'] = time.time() - start_time

    if verbose:
        print("\n" + "=" * 50)
        print("RESULTS")
        print("=" * 50)
        print(f"Piece Accuracy:    {metrics.piece_accuracy:.1%}")
        print(f"Rotation Accuracy: {metrics.rotation_accuracy:.1%}")
        print(f"Neighbor Accuracy: {metrics.neighbor_accuracy:.1%}")
        print(f"Combined Accuracy: {metrics.combined_accuracy:.1%}")
        print(f"\nPSNR: {visual_metrics['psnr']:.2f} dB")
        print(f"SSIM: {visual_metrics['ssim']:.4f}")
        print(f"\nTotal time: {results['total_time']:.2f}s")
        print(f"Output saved to: {output_path}")

    return results


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Image Jigsaw Puzzle Reconstruction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py image.jpg
  python main.py image.jpg --grid 5x5 --method simulated_annealing
  python main.py image.jpg --no-rotation --features color,texture,deep
        """
    )

    parser.add_argument('image', type=str, help='Input image path')
    parser.add_argument('--grid', type=str, default='4x4',
                        help='Grid size as ROWSxCOLS (default: 4x4)')
    parser.add_argument('--no-rotation', action='store_true',
                        help='Disable piece rotation')
    parser.add_argument('--features', type=str, default='color,texture',
                        help='Comma-separated features: color,texture,local,deep')
    parser.add_argument('--method', type=str, default='local_search',
                        choices=['greedy', 'local_search', 'simulated_annealing', 'beam_search'],
                        help='Reconstruction method (default: local_search)')
    parser.add_argument('-o', '--output', type=str, default='output',
                        help='Output directory (default: output)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('-q', '--quiet', action='store_true',
                        help='Suppress progress output')

    args = parser.parse_args()

    # Parse grid size
    try:
        parts = args.grid.lower().split('x')
        grid_rows = int(parts[0])
        grid_cols = int(parts[1]) if len(parts) > 1 else grid_rows
    except ValueError:
        print(f"Error: Invalid grid format '{args.grid}'. Use ROWSxCOLS (e.g., 4x4)")
        sys.exit(1)

    # Parse features
    features = args.features.lower().split(',')
    use_color = 'color' in features
    use_texture = 'texture' in features
    use_local = 'local' in features
    use_deep = 'deep' in features

    # Check image exists
    if not Path(args.image).exists():
        print(f"Error: Image not found: {args.image}")
        sys.exit(1)

    # Run reconstruction
    try:
        results = reconstruct_puzzle(
            image_path=args.image,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            allow_rotation=not args.no_rotation,
            use_color=use_color,
            use_texture=use_texture,
            use_local=use_local,
            use_deep=use_deep,
            method=args.method,
            output_dir=args.output,
            seed=args.seed,
            verbose=not args.quiet
        )
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
