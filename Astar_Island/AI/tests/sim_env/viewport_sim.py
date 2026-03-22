"""
Viewport Simulator for the A* Island Test Environment
=======================================================
Generates realistic viewport query results from stored ground-truth data,
replicating exactly what the live POST /simulate endpoint returns.

Design principles:
1. FIDELITY: Use real stored observations when available (exact API responses).
2. STOCHASTICITY: When no stored obs, sample from GT distribution to reproduce
   the real simulation's stochastic nature (each simulation run is one draw).
3. REPRODUCIBILITY: Accept a seed for deterministic sampling in tests.
4. REALISTIC SETTLEMENTS: Reconstruct plausible year-50 settlement data from
   initial settlements when no real data is available.

Real /simulate response format:
  {
    "grid":        [[...], ...]  (h x w) terrain IDs at year 50
    "settlements": [{x, y, population, food, wealth, defense,
                     has_port, alive, owner_id}, ...]
    "viewport":    {"x": x, "y": y, "w": w, "h": h}
    "width":       40
    "height":      40
    "queries_used": int
    "queries_max":  50
  }
"""

import numpy as np
from typing import Optional
from tests.sim_env.data_loader import SeedData, ViewportObservation


# ─── Terrain ID helpers ───────────────────────────────────────────────────────

# Maps GT class index → canonical terrain ID
CLASS_TO_TERRAIN_ID = {
    0: None,  # "Empty" — actual ID depends on initial map (ocean=10, plains=11)
    1: 1,     # Settlement
    2: 2,     # Ruin
    3: 3,     # Settlement variant
    4: 4,     # Forest
    5: 5,     # Mountain
}

# Reverse: terrain ID → GT class
TERRAIN_TO_CLASS = {10: 0, 11: 0, 0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}


def terrain_id_to_class(tid: int) -> int:
    return TERRAIN_TO_CLASS.get(int(tid), 0)


def class_to_terrain_id(cls: int, init_id: int) -> int:
    """
    Convert a GT class index to a terrain ID.
    For class 0 (Empty), use the initial map's terrain ID to preserve
    ocean vs. plains distinction.
    """
    if cls == 0:
        return int(init_id) if int(init_id) in (10, 11, 0) else 11
    return CLASS_TO_TERRAIN_ID[cls]


# ─── Settlement reconstruction ────────────────────────────────────────────────

def _scale_settlement_attributes(s: dict, rng: np.random.Generator) -> dict:
    """
    Project initial settlement attributes to plausible year-50 values.
    Year-50 settlements are generally larger and more developed.
    We apply a random growth multiplier drawn from a log-normal distribution
    calibrated against the stored real observations.
    """
    # Log-normal growth: median ~3× initial, std factor ~2
    growth = float(rng.lognormal(mean=1.1, sigma=0.6))
    growth = np.clip(growth, 0.3, 10.0)

    # alive probability: initial settlements usually survive
    alive = bool(rng.random() > 0.15)

    return {
        "x":          s.get("x", 0),
        "y":          s.get("y", 0),
        "population": round(float(s.get("population", 1.0)) * growth, 3),
        "food":       round(float(rng.uniform(0.1, 2.0)), 3),
        "wealth":     round(float(rng.uniform(0.0, 3.0)), 3),
        "defense":    round(float(s.get("defense", 1.0)) * rng.uniform(0.8, 1.5), 3),
        "has_port":   bool(s.get("has_port", False)),
        "alive":      alive,
        "owner_id":   s.get("owner_id", int(rng.integers(1, 200))),
    }


def _get_viewport_settlements(init_settlements: list, x: int, y: int, w: int, h: int,
                               rng: np.random.Generator) -> list:
    """
    Generate plausible year-50 settlements within the viewport rectangle.
    Uses initial settlement positions + stochastic attribute projection.
    """
    result = []
    for s in init_settlements:
        sx, sy = s.get("x", -1), s.get("y", -1)
        # Check if settlement falls within the viewport (global coords)
        if x <= sx < x + w and y <= sy < y + h:
            # Convert global coords → viewport-local coords
            local = _scale_settlement_attributes(s, rng)
            local["x"] = sx - x
            local["y"] = sy - y
            result.append(local)
    return result


# ─── Core Viewport Simulator ──────────────────────────────────────────────────

class ViewportSimulator:
    """
    Generates /simulate API responses for a single seed.

    Priority order for response generation:
    1. Exact stored observation (if one overlaps the requested viewport)
    2. GT-sampled simulation (draw terrain from GT distribution per-cell)
    """

    def __init__(self, seed_data: SeedData, rng_seed: Optional[int] = None):
        self.seed    = seed_data
        self.rng     = np.random.default_rng(rng_seed)
        self._query_counter = 0
        self.queries_max    = 50

        # Index stored observations by (x, y, w, h) for O(1) lookup
        self._obs_index: dict[tuple, ViewportObservation] = {}
        for obs in seed_data.observations:
            key = (obs.x, obs.y, obs.w, obs.h)
            self._obs_index[key] = obs

        # Precompute per-cell terrain IDs from GT distribution (argmax = MAP estimate)
        # Used as fallback when no stored obs available.
        if seed_data.gt_distribution is not None:
            self._gt_argmax = seed_data.gt_distribution.argmax(axis=-1)  # (40,40)
        else:
            # No GT: use initial grid as best guess
            self._gt_argmax = None

    def simulate(self, x: int, y: int, w: int = 15, h: int = 15,
                 mode: str = "sample") -> dict:
        """
        Simulate a viewport query at (x, y) with size (w, h).

        Args:
            x, y:  top-left corner (global map coordinates, 0-indexed)
            w, h:  viewport dimensions (max 15 × 15)
            mode:  "sample"  — sample terrain from GT distribution (stochastic)
                   "argmax"  — use MAP estimate (deterministic)
                   "stored"  — only use stored obs (raises if not found)

        Returns:
            dict matching the real /simulate response format.
        """
        w, h = min(w, 15), min(h, 15)
        x = max(0, min(x, 40 - w))
        y = max(0, min(y, 40 - h))

        self._query_counter += 1

        # Priority 1: use stored real observation
        stored = self._obs_index.get((x, y, w, h))
        if stored is not None:
            grid = stored.grid.tolist() if stored.grid.ndim > 0 else []
            return {
                "grid":        grid,
                "settlements": stored.settlements,
                "viewport":    {"x": x, "y": y, "w": w, "h": h},
                "width":       40,
                "height":      40,
                "queries_used": self._query_counter,
                "queries_max":  self.queries_max,
                "_source":     "stored_observation",
            }

        if mode == "stored":
            raise KeyError(f"No stored observation for viewport ({x},{y},{w},{h})")

        # Priority 2: generate from GT distribution
        grid_2d = self._generate_grid(x, y, w, h, mode=mode)
        settlements = _get_viewport_settlements(
            self.seed.init_settlements, x, y, w, h, self.rng
        )

        return {
            "grid":        grid_2d.tolist(),
            "settlements": settlements,
            "viewport":    {"x": x, "y": y, "w": w, "h": h},
            "width":       40,
            "height":      40,
            "queries_used": self._query_counter,
            "queries_max":  self.queries_max,
            "_source":     "gt_sampled" if mode == "sample" else "gt_argmax",
        }

    def _generate_grid(self, x: int, y: int, w: int, h: int,
                       mode: str) -> np.ndarray:
        """Generate (h, w) terrain ID array for the viewport from GT."""
        grid = np.zeros((h, w), dtype=np.int32)

        for row in range(h):
            for col in range(w):
                map_r = y + row
                map_c = x + col
                if map_r >= 40 or map_c >= 40:
                    grid[row, col] = 11  # out-of-bounds → plains
                    continue

                if self.seed.gt_distribution is not None:
                    probs = self.seed.gt_distribution[map_r, map_c]  # (6,)
                    if mode == "sample":
                        cls = int(self.rng.choice(6, p=probs / probs.sum()))
                    else:
                        cls = int(probs.argmax())
                elif self._gt_argmax is not None:
                    cls = int(self._gt_argmax[map_r, map_c])
                else:
                    cls = int(terrain_id_to_class(self.seed.init_grid[map_r, map_c]))

                init_id = int(self.seed.init_grid[map_r, map_c])
                grid[row, col] = class_to_terrain_id(cls, init_id)

        return grid

    def reset(self):
        """Reset query counter (for re-running experiments)."""
        self._query_counter = 0
        self.rng = np.random.default_rng()   # new random state


# ─── Multi-seed viewport simulator factory ────────────────────────────────────

class RoundSimulator:
    """
    Manages ViewportSimulator instances for all seeds in a round.
    Provides the same interface as calling utils.simulate() would.
    """

    def __init__(self, round_data, mode: str = "sample",
                 rng_seed: Optional[int] = None):
        """
        Args:
            round_data: RoundData object from DataLoader
            mode:       default simulation mode ("sample" or "argmax")
            rng_seed:   base RNG seed; each seed gets rng_seed + seed_index
        """
        self.round_data = round_data
        self.mode = mode
        self._simulators: dict[int, ViewportSimulator] = {}

        for sd in round_data.seeds:
            seed_rng = None if rng_seed is None else rng_seed + sd.seed_index
            self._simulators[sd.seed_index] = ViewportSimulator(sd, rng_seed=seed_rng)

    def simulate(self, round_id: str, seed_index: int,
                 x: int, y: int, w: int = 15, h: int = 15) -> dict:
        """Drop-in replacement for utils.simulate()."""
        if round_id != self.round_data.round_id:
            raise ValueError(f"This simulator is for round {self.round_data.round_id}")
        sim = self._simulators[seed_index]
        return sim.simulate(x, y, w, h, mode=self.mode)

    def get_query_counts(self) -> dict[int, int]:
        """Return queries used per seed."""
        return {si: s._query_counter for si, s in self._simulators.items()}

    def reset_all(self):
        """Reset all seed simulators."""
        for s in self._simulators.values():
            s.reset()

    def get_ground_truth(self, seed_index: int) -> Optional[np.ndarray]:
        """Return (40, 40, 6) GT distribution for a seed, or None."""
        return self.round_data.seeds[seed_index].gt_distribution


# ─── Viewport strategy helpers ────────────────────────────────────────────────

# Pre-defined query strategies (list of (x, y) positions)

def make_grid_strategy(cols: int = 3, rows: int = 3, size: int = 15) -> list[tuple]:
    """
    Regular grid of non-overlapping viewports.
    With size=15: 3×3 = 9 viewports covering most of the 40×40 map.
    """
    step = size
    positions = []
    for r in range(rows):
        for c in range(cols):
            positions.append((c * step, r * step))
    return positions


def make_spiral_strategy(n: int = 10, size: int = 15) -> list[tuple]:
    """
    Spiral from centre outward, biased toward unexplored areas.
    """
    cx, cy = 12, 12  # Centre-ish
    positions = [(cx, cy)]
    angles = np.linspace(0, 4 * np.pi, n - 1)
    radii  = np.linspace(0, 25, n - 1)
    for angle, r in zip(angles, radii):
        x = int(np.clip(cx + r * np.cos(angle), 0, 40 - size))
        y = int(np.clip(cy + r * np.sin(angle), 0, 40 - size))
        positions.append((x, y))
    return positions[:n]


AGENT_DEFAULT_COORDS = [
    (0, 0), (13, 0), (25, 0),
    (0, 13), (13, 13), (25, 13),
    (0, 25), (13, 25), (25, 25),
    (12, 12),
]

STRATEGIES = {
    "agent_default":  AGENT_DEFAULT_COORDS,
    "grid_3x3":       make_grid_strategy(3, 3, 15),
    "grid_uniform":   [(c, r) for r in [0, 10, 20] for c in [0, 10, 20, 30]],
    "corners":        [(0, 0), (25, 0), (0, 25), (25, 25), (12, 12)],
    "full_coverage":  [(c, r) for r in range(0, 40, 13) for c in range(0, 40, 13)],
}
