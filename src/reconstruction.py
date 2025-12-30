"""
Global Reconstruction Algorithm Module

Implements algorithms for solving the puzzle placement and orientation problem:
- Greedy construction
- Local search optimization
- Simulated annealing
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass
from enum import Enum
import heapq

from .puzzle_generator import Puzzle, PuzzlePiece
from .adjacency import AdjacencyModel


@dataclass
class Configuration:
    """Represents a puzzle configuration (placement and orientations)."""
    placement: Dict[Tuple[int, int], int]  # (row, col) -> piece_index
    orientations: Dict[int, int]  # piece_index -> rotation (0, 90, 180, 270)
    score: float = 0.0

    def copy(self) -> 'Configuration':
        """Create a deep copy of the configuration."""
        return Configuration(
            placement=dict(self.placement),
            orientations=dict(self.orientations),
            score=self.score
        )


class ReconstructionMethod(Enum):
    """Available reconstruction methods."""
    GREEDY = "greedy"
    LOCAL_SEARCH = "local_search"
    SIMULATED_ANNEALING = "simulated_annealing"
    BEAM_SEARCH = "beam_search"


class PuzzleReconstructor:
    """
    Solves the global puzzle reconstruction problem.

    Given piece compatibility scores, finds the optimal placement
    and orientation of all pieces in the grid.
    """

    SIDES = ['top', 'right', 'bottom', 'left']
    # Direction offsets for each side: (row_delta, col_delta)
    SIDE_OFFSETS = {
        'top': (-1, 0),
        'bottom': (1, 0),
        'left': (0, -1),
        'right': (0, 1)
    }
    ADJACENT_SIDES = {
        'right': 'left',
        'left': 'right',
        'top': 'bottom',
        'bottom': 'top'
    }

    def __init__(
        self,
        adjacency_model: AdjacencyModel,
        puzzle: Puzzle,
        allow_rotation: bool = True
    ):
        """
        Initialize reconstructor.

        Args:
            adjacency_model: Model for computing piece compatibility
            puzzle: Puzzle to reconstruct
            allow_rotation: Whether pieces can be rotated
        """
        self.adjacency_model = adjacency_model
        self.puzzle = puzzle
        self.allow_rotation = allow_rotation

        self.grid_shape = puzzle.grid_shape
        self.P, self.Q = self.grid_shape
        self.N = puzzle.num_pieces

        self.rotations = [0, 90, 180, 270] if allow_rotation else [0]

        # Piece index to piece mapping
        self.pieces = {p.index: p for p in puzzle.pieces}

    def reconstruct(
        self,
        method: ReconstructionMethod = ReconstructionMethod.GREEDY,
        **kwargs
    ) -> Configuration:
        """
        Reconstruct the puzzle using specified method.

        Args:
            method: Reconstruction method to use
            **kwargs: Method-specific parameters

        Returns:
            Best configuration found
        """
        if method == ReconstructionMethod.GREEDY:
            return self.greedy_reconstruct(**kwargs)
        elif method == ReconstructionMethod.LOCAL_SEARCH:
            return self.local_search_reconstruct(**kwargs)
        elif method == ReconstructionMethod.SIMULATED_ANNEALING:
            return self.simulated_annealing_reconstruct(**kwargs)
        elif method == ReconstructionMethod.BEAM_SEARCH:
            return self.beam_search_reconstruct(**kwargs)
        else:
            raise ValueError(f"Unknown method: {method}")

    def greedy_reconstruct(
        self,
        start_piece: int = None,
        start_rotation: int = 0
    ) -> Configuration:
        """
        Greedy reconstruction starting from a seed piece.

        Places pieces one at a time, always choosing the best match
        for an open position.

        Args:
            start_piece: Index of piece to place first (random if None)
            start_rotation: Rotation of starting piece

        Returns:
            Resulting configuration
        """
        # Initialize configuration
        config = Configuration(placement={}, orientations={})

        # Available pieces
        available = set(self.pieces.keys())

        # Select starting piece
        if start_piece is None:
            start_piece = list(available)[0]

        # Place first piece at center of grid
        start_row, start_col = self.P // 2, self.Q // 2
        config.placement[(start_row, start_col)] = start_piece
        config.orientations[start_piece] = start_rotation
        available.remove(start_piece)

        # Priority queue of (neg_score, row, col, piece_idx, rotation)
        # We use negative score because heapq is a min-heap
        frontier = []

        # Add neighbors of starting piece to frontier
        self._add_neighbors_to_frontier(
            frontier, start_row, start_col, config, available
        )

        # Greedy placement
        while available and frontier:
            _, row, col, piece_idx, rotation = heapq.heappop(frontier)

            # Skip if position already filled or piece already used
            if (row, col) in config.placement or piece_idx not in available:
                continue

            # Place piece
            config.placement[(row, col)] = piece_idx
            config.orientations[piece_idx] = rotation
            available.remove(piece_idx)

            # Add new neighbors to frontier
            self._add_neighbors_to_frontier(frontier, row, col, config, available)

        # Handle remaining pieces (if any)
        if available:
            config = self._place_remaining_pieces(config, available)

        # Compute final score
        config.score = self.compute_total_score(config)

        return config

    def _add_neighbors_to_frontier(
        self,
        frontier: List,
        row: int,
        col: int,
        config: Configuration,
        available: Set[int]
    ):
        """Add candidate placements for neighbors of (row, col) to frontier."""
        placed_piece = config.placement[(row, col)]
        placed_rotation = config.orientations[placed_piece]

        for side in self.SIDES:
            dr, dc = self.SIDE_OFFSETS[side]
            nr, nc = row + dr, col + dc

            # Check bounds and if position is empty
            if not (0 <= nr < self.P and 0 <= nc < self.Q):
                continue
            if (nr, nc) in config.placement:
                continue

            adjacent_side = self.ADJACENT_SIDES[side]

            # Find best piece for this position
            for piece_idx in available:
                for rotation in self.rotations:
                    score = self.adjacency_model.compute_compatibility(
                        placed_piece, side, piece_idx, adjacent_side,
                        placed_rotation, rotation
                    )
                    heapq.heappush(frontier, (-score, nr, nc, piece_idx, rotation))

    def _place_remaining_pieces(
        self,
        config: Configuration,
        available: Set[int]
    ) -> Configuration:
        """Place any remaining pieces in empty positions."""
        # Find empty positions
        all_positions = {(r, c) for r in range(self.P) for c in range(self.Q)}
        filled = set(config.placement.keys())
        empty = all_positions - filled

        # Place remaining pieces
        for piece_idx, (row, col) in zip(list(available), empty):
            # Find best rotation
            best_rotation = 0
            best_score = -np.inf

            for rotation in self.rotations:
                score = self._compute_position_score(
                    row, col, piece_idx, rotation, config
                )
                if score > best_score:
                    best_score = score
                    best_rotation = rotation

            config.placement[(row, col)] = piece_idx
            config.orientations[piece_idx] = best_rotation

        return config

    def _compute_position_score(
        self,
        row: int,
        col: int,
        piece_idx: int,
        rotation: int,
        config: Configuration
    ) -> float:
        """Compute total compatibility score for placing piece at position."""
        score = 0.0

        for side in self.SIDES:
            dr, dc = self.SIDE_OFFSETS[side]
            nr, nc = row + dr, col + dc

            if (nr, nc) not in config.placement:
                continue

            neighbor_idx = config.placement[(nr, nc)]
            neighbor_rot = config.orientations[neighbor_idx]
            adjacent_side = self.ADJACENT_SIDES[side]

            score += self.adjacency_model.compute_compatibility(
                piece_idx, side, neighbor_idx, adjacent_side,
                rotation, neighbor_rot
            )

        return score

    def local_search_reconstruct(
        self,
        initial_config: Configuration = None,
        max_iterations: int = 1000,
        num_restarts: int = 5
    ) -> Configuration:
        """
        Local search optimization with random restarts.

        Args:
            initial_config: Starting configuration (greedy if None)
            max_iterations: Maximum iterations per restart
            num_restarts: Number of random restarts

        Returns:
            Best configuration found
        """
        best_config = None
        best_score = -np.inf

        for restart in range(num_restarts):
            # Initialize with greedy or random
            if restart == 0 and initial_config is not None:
                config = initial_config.copy()
            else:
                # Random starting piece
                start_piece = np.random.choice(list(self.pieces.keys()))
                start_rotation = np.random.choice(self.rotations)
                config = self.greedy_reconstruct(start_piece, start_rotation)

            # Local search
            config = self._local_search(config, max_iterations)

            if config.score > best_score:
                best_score = config.score
                best_config = config

        return best_config

    def _local_search(
        self,
        config: Configuration,
        max_iterations: int
    ) -> Configuration:
        """Run local search from given configuration."""
        current_score = self.compute_total_score(config)
        config.score = current_score

        improved = True
        iteration = 0

        while improved and iteration < max_iterations:
            improved = False
            iteration += 1

            # Try swapping pairs of pieces
            positions = list(config.placement.keys())
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    pos_i, pos_j = positions[i], positions[j]
                    piece_i = config.placement[pos_i]
                    piece_j = config.placement[pos_j]

                    # Try swap
                    config.placement[pos_i] = piece_j
                    config.placement[pos_j] = piece_i

                    # Try all rotation combinations
                    best_rots = (config.orientations[piece_i], config.orientations[piece_j])
                    best_swap_score = current_score

                    for rot_i in self.rotations:
                        for rot_j in self.rotations:
                            config.orientations[piece_j] = rot_i
                            config.orientations[piece_i] = rot_j

                            new_score = self.compute_total_score(config)
                            if new_score > best_swap_score:
                                best_swap_score = new_score
                                best_rots = (rot_i, rot_j)

                    if best_swap_score > current_score:
                        # Accept swap
                        config.orientations[piece_j] = best_rots[0]
                        config.orientations[piece_i] = best_rots[1]
                        current_score = best_swap_score
                        improved = True
                    else:
                        # Revert swap
                        config.placement[pos_i] = piece_i
                        config.placement[pos_j] = piece_j

            # Try rotation changes
            for pos in positions:
                piece = config.placement[pos]
                current_rot = config.orientations[piece]

                for rot in self.rotations:
                    if rot == current_rot:
                        continue

                    config.orientations[piece] = rot
                    new_score = self.compute_total_score(config)

                    if new_score > current_score:
                        current_score = new_score
                        improved = True
                    else:
                        config.orientations[piece] = current_rot

        config.score = current_score
        return config

    def simulated_annealing_reconstruct(
        self,
        initial_temp: float = 10.0,
        cooling_rate: float = 0.995,
        min_temp: float = 0.01,
        max_iterations: int = 10000
    ) -> Configuration:
        """
        Simulated annealing optimization.

        Args:
            initial_temp: Starting temperature
            cooling_rate: Temperature decay rate per iteration
            min_temp: Minimum temperature
            max_iterations: Maximum iterations

        Returns:
            Best configuration found
        """
        # Start with greedy solution
        config = self.greedy_reconstruct()
        current_score = self.compute_total_score(config)

        best_config = config.copy()
        best_score = current_score

        temp = initial_temp
        positions = list(config.placement.keys())

        for iteration in range(max_iterations):
            if temp < min_temp:
                break

            # Generate neighbor
            neighbor = config.copy()

            # Random move: swap or rotate
            if np.random.random() < 0.5 and len(positions) >= 2:
                # Swap two pieces
                idx_i, idx_j = np.random.choice(len(positions), 2, replace=False)
                pos_i, pos_j = positions[idx_i], positions[idx_j]

                piece_i = neighbor.placement[pos_i]
                piece_j = neighbor.placement[pos_j]

                neighbor.placement[pos_i] = piece_j
                neighbor.placement[pos_j] = piece_i
            else:
                # Rotate a random piece
                pos = positions[np.random.randint(len(positions))]
                piece = neighbor.placement[pos]
                new_rot = np.random.choice(self.rotations)
                neighbor.orientations[piece] = new_rot

            neighbor_score = self.compute_total_score(neighbor)
            delta = neighbor_score - current_score

            # Accept or reject
            if delta > 0 or np.random.random() < np.exp(delta / temp):
                config = neighbor
                current_score = neighbor_score

                if current_score > best_score:
                    best_config = config.copy()
                    best_score = current_score

            # Cool down
            temp *= cooling_rate

        best_config.score = best_score
        return best_config

    def beam_search_reconstruct(
        self,
        beam_width: int = 10
    ) -> Configuration:
        """
        Beam search reconstruction.

        Maintains multiple partial solutions and expands the best ones.

        Args:
            beam_width: Number of candidates to keep at each step

        Returns:
            Best configuration found
        """
        # Initialize beam with different starting pieces
        beam = []
        piece_indices = list(self.pieces.keys())

        for start_piece in piece_indices[:beam_width]:
            for rotation in self.rotations[:1]:  # Just one rotation to start
                config = Configuration(
                    placement={(self.P // 2, self.Q // 2): start_piece},
                    orientations={start_piece: rotation}
                )
                config.score = 0.0
                beam.append(config)

        # Track placed positions
        placed_count = 1

        while placed_count < self.N:
            candidates = []

            for config in beam:
                # Find frontier positions
                frontier = self._get_frontier_positions(config)
                available = set(piece_indices) - set(config.orientations.keys())

                if not frontier or not available:
                    candidates.append(config)
                    continue

                # Expand each frontier position
                for (row, col, adj_piece, adj_side) in frontier[:3]:  # Limit expansion
                    for piece_idx in list(available)[:5]:  # Limit pieces
                        for rotation in self.rotations:
                            new_config = config.copy()
                            new_config.placement[(row, col)] = piece_idx
                            new_config.orientations[piece_idx] = rotation

                            # Compute incremental score
                            adj_rot = config.orientations[adj_piece]
                            adj_side_opp = self.ADJACENT_SIDES[adj_side]

                            score_delta = self.adjacency_model.compute_compatibility(
                                adj_piece, adj_side, piece_idx, adj_side_opp,
                                adj_rot, rotation
                            )
                            new_config.score = config.score + score_delta
                            candidates.append(new_config)

            # Keep best candidates
            candidates.sort(key=lambda c: -c.score)
            beam = candidates[:beam_width]
            placed_count += 1

        # Return best from beam
        best = max(beam, key=lambda c: c.score)
        best.score = self.compute_total_score(best)
        return best

    def _get_frontier_positions(
        self,
        config: Configuration
    ) -> List[Tuple[int, int, int, str]]:
        """Get empty positions adjacent to placed pieces."""
        frontier = []

        for (row, col), piece_idx in config.placement.items():
            for side in self.SIDES:
                dr, dc = self.SIDE_OFFSETS[side]
                nr, nc = row + dr, col + dc

                if not (0 <= nr < self.P and 0 <= nc < self.Q):
                    continue
                if (nr, nc) in config.placement:
                    continue

                frontier.append((nr, nc, piece_idx, side))

        return frontier

    def compute_total_score(self, config: Configuration) -> float:
        """
        Compute total adjacency score for a configuration.

        Args:
            config: Configuration to evaluate

        Returns:
            Sum of compatibility scores for all adjacent pairs
        """
        total = 0.0

        for (row, col), piece_idx in config.placement.items():
            rotation = config.orientations[piece_idx]

            # Check right neighbor
            if (row, col + 1) in config.placement:
                neighbor_idx = config.placement[(row, col + 1)]
                neighbor_rot = config.orientations[neighbor_idx]

                total += self.adjacency_model.compute_compatibility(
                    piece_idx, 'right', neighbor_idx, 'left',
                    rotation, neighbor_rot
                )

            # Check bottom neighbor
            if (row + 1, col) in config.placement:
                neighbor_idx = config.placement[(row + 1, col)]
                neighbor_rot = config.orientations[neighbor_idx]

                total += self.adjacency_model.compute_compatibility(
                    piece_idx, 'bottom', neighbor_idx, 'top',
                    rotation, neighbor_rot
                )

        return total

    def reconstruct_image(self, config: Configuration) -> np.ndarray:
        """
        Reconstruct the image from a configuration.

        Args:
            config: Configuration with placements and orientations

        Returns:
            Reconstructed image as numpy array
        """
        h, w = self.puzzle.piece_shape
        C = self.puzzle.original_image.shape[2]

        reconstructed = np.zeros((self.P * h, self.Q * w, C), dtype=np.uint8)

        for (row, col), piece_idx in config.placement.items():
            piece = self.pieces[piece_idx]
            rotation = config.orientations[piece_idx]

            # Get piece image and apply rotation to restore
            img = piece.image.copy()

            # Undo the shuffling rotation first
            if piece.rotation != 0:
                restore_rot = (360 - piece.rotation) % 360
                img = np.rot90(img, k=restore_rot // 90)

            # Apply configuration rotation
            if rotation != 0:
                img = np.rot90(img, k=rotation // 90)

            # Place in reconstructed image
            y_start = row * h
            x_start = col * w
            reconstructed[y_start:y_start + h, x_start:x_start + w, :] = img

        return reconstructed
