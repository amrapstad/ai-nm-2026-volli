"""
Data Loader for the A* Island Test Environment
===============================================
Loads, validates, and indexes all available round data from data/raw/.

Each round contains:
  - round_id (UUID)
  - 5 seeds, each with:
      - initial_info: {"grid": (40,40) terrain IDs, "settlements": [...]}
      - observations: list of viewport results from live play (may be empty)
      - ground_truth: {"ground_truth": (40,40,6) float, "score": float, ...}

Terrain IDs in grid:
  1=Settlement, 2=Ruin, 3=SettlementVariant, 4=Forest, 5=Mountain,
  10=Ocean, 11=Plains

GT class mapping (one_hot_encode):
  Class 0 = Empty  (terrain IDs 0, 10, 11)
  Class 1 = Settlement (ID 1)
  Class 2 = Ruin (ID 2)
  Class 3 = SettlementVariant (ID 3)
  Class 4 = Forest (ID 4)
  Class 5 = Mountain (ID 5)
"""

import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# ─── Data Classes ─────────────────────────────────────────────────────────────

@dataclass
class ViewportObservation:
    """A single viewport query result as recorded during live play."""
    x: int
    y: int
    w: int
    h: int
    grid: np.ndarray           # (h, w) terrain IDs
    settlements: list          # year-50 settlement objects
    queries_used: int = 0
    queries_max: int = 50


@dataclass
class SeedData:
    """All data for one seed within a round."""
    seed_index: int
    init_grid: np.ndarray      # (40, 40) terrain IDs at year 0
    init_settlements: list     # year-0 settlement objects
    observations: list         # list of ViewportObservation
    gt_distribution: Optional[np.ndarray] = None   # (40, 40, 6) float32
    gt_score: Optional[float] = None               # API-reported tournament score


@dataclass
class RoundData:
    """All data for one complete round."""
    round_id: str
    round_number: int          # 1-indexed ordinal assigned during load
    seeds: list                # list of SeedData, length 5
    file_path: str = ""

    @property
    def seeds_with_gt(self):
        return [s for s in self.seeds if s.gt_distribution is not None]

    @property
    def total_observations(self):
        return sum(len(s.observations) for s in self.seeds)


# ─── Loader ───────────────────────────────────────────────────────────────────

class DataLoader:
    """
    Loads all round JSON files from a directory.
    Provides indexed access to rounds and seeds.
    Validates data integrity.
    """

    def __init__(self, data_dir: str = None):
        if data_dir is None:
            # Default: two levels up from this file → AI root → data/raw
            here = Path(__file__).parent.parent.parent
            data_dir = here / "data" / "raw"
        self.data_dir = Path(data_dir)
        self._rounds: list[RoundData] = []
        self._round_by_id: dict[str, RoundData] = {}
        self._loaded = False

    # ── Public Interface ──────────────────────────────────────────────────────

    def load(self, require_gt: bool = True) -> "DataLoader":
        """Load all JSON files. Call once before using any other methods."""
        files = sorted(self.data_dir.glob("round_*.json"))
        if not files:
            raise FileNotFoundError(f"No round_*.json files found in {self.data_dir}")

        for i, f in enumerate(files, start=1):
            try:
                rd = self._load_file(f, round_number=i)
                if require_gt and not rd.seeds_with_gt:
                    continue   # skip rounds with no GT at all
                self._rounds.append(rd)
                self._round_by_id[rd.round_id] = rd
            except Exception as e:
                print(f"[DataLoader] Warning: skipping {f.name}: {e}")

        self._loaded = True
        return self

    @property
    def rounds(self) -> list[RoundData]:
        self._ensure_loaded()
        return self._rounds

    def get_round(self, round_id: str) -> RoundData:
        self._ensure_loaded()
        if round_id not in self._round_by_id:
            raise KeyError(f"Round {round_id} not found")
        return self._round_by_id[round_id]

    def get_seed(self, round_id: str, seed_index: int) -> SeedData:
        rd = self.get_round(round_id)
        matches = [s for s in rd.seeds if s.seed_index == seed_index]
        if not matches:
            raise KeyError(f"Seed {seed_index} not found in round {round_id}")
        return matches[0]

    def summary(self) -> str:
        """Human-readable dataset summary."""
        self._ensure_loaded()
        total_seeds   = sum(len(r.seeds) for r in self._rounds)
        seeds_with_gt = sum(len(r.seeds_with_gt) for r in self._rounds)
        total_obs     = sum(r.total_observations for r in self._rounds)
        rounds_obs    = sum(1 for r in self._rounds if r.total_observations > 0)

        lines = [
            "=" * 55,
            "  A* Island Dataset Summary",
            "=" * 55,
            f"  Rounds loaded         : {len(self._rounds)}",
            f"  Seeds total           : {total_seeds}",
            f"  Seeds with ground truth: {seeds_with_gt}",
            f"  Rounds with saved obs  : {rounds_obs}",
            f"  Total viewport obs     : {total_obs}",
            "─" * 55,
        ]
        for r in self._rounds:
            lines.append(
                f"  [{r.round_number:02d}] {r.round_id[:8]}…  "
                f"seeds_gt={len(r.seeds_with_gt)}/5  "
                f"obs={r.total_observations}"
            )
        lines.append("=" * 55)
        return "\n".join(lines)

    def get_splits(self, test_round_id: str):
        """
        Return (train_rounds, test_round) for leave-one-out evaluation.
        All other rounds are 'train'; the specified round is 'test'.
        """
        self._ensure_loaded()
        test  = self.get_round(test_round_id)
        train = [r for r in self._rounds if r.round_id != test_round_id]
        return train, test

    def iter_loo_splits(self):
        """
        Iterate over all leave-one-out splits.
        Yields (train_rounds, test_round) for each round.
        Only uses rounds that have GT data.
        """
        self._ensure_loaded()
        rounds_with_gt = [r for r in self._rounds if r.seeds_with_gt]
        for test in rounds_with_gt:
            train = [r for r in rounds_with_gt if r.round_id != test.round_id]
            yield train, test

    # ── Private ───────────────────────────────────────────────────────────────

    def _ensure_loaded(self):
        if not self._loaded:
            raise RuntimeError("Call .load() before accessing data")

    def _load_file(self, path: Path, round_number: int) -> RoundData:
        with open(path) as f:
            raw = json.load(f)

        round_id = raw.get("round_id", path.stem.replace("round_", ""))
        raw_seeds = raw.get("seeds", [])

        seeds = []
        for rs in raw_seeds:
            seeds.append(self._parse_seed(rs))

        # Sort by seed_index for deterministic ordering
        seeds.sort(key=lambda s: s.seed_index)

        return RoundData(
            round_id=round_id,
            round_number=round_number,
            seeds=seeds,
            file_path=str(path),
        )

    def _parse_seed(self, raw: dict) -> SeedData:
        si   = raw["seed_index"]
        info = raw.get("initial_info", {})

        init_grid = np.array(info.get("grid", np.zeros((40, 40))), dtype=np.int32)
        init_sett = info.get("settlements", [])

        # Parse viewport observations
        obs_list = []
        for o in raw.get("observations", []):
            vp = o.get("viewport", {})
            res = o.get("result", {})
            grid_raw = res.get("grid", [])
            obs_list.append(ViewportObservation(
                x=vp.get("x", 0),
                y=vp.get("y", 0),
                w=vp.get("w", 15),
                h=vp.get("h", 15),
                grid=np.array(grid_raw, dtype=np.int32) if grid_raw else np.zeros((15, 15), dtype=np.int32),
                settlements=res.get("settlements", []),
                queries_used=res.get("queries_used", 0),
                queries_max=res.get("queries_max", 50),
            ))

        # Parse ground truth
        gt_dist  = None
        gt_score = None
        gt_raw = raw.get("ground_truth")
        if gt_raw:
            if isinstance(gt_raw, dict):
                gt_arr  = np.array(gt_raw.get("ground_truth", []), dtype=np.float32)
                gt_score = gt_raw.get("score")
            else:
                gt_arr = np.array(gt_raw, dtype=np.float32)
            if gt_arr.ndim == 3 and gt_arr.shape == (40, 40, 6):
                gt_dist = gt_arr
            elif gt_arr.ndim == 2:
                # Integer class map — convert to one-hot
                from tests.sim_env.scoring import class_map_to_distribution
                gt_dist = class_map_to_distribution(gt_arr)

        return SeedData(
            seed_index=si,
            init_grid=init_grid,
            init_settlements=init_sett,
            observations=obs_list,
            gt_distribution=gt_dist,
            gt_score=gt_score,
        )

    # ── Utility: fetch-round compatible response format ────────────────────────

    def as_fetch_round_response(self, round_id: str) -> dict:
        """
        Return data in the same format as the real GET /rounds/{round_id} response:
        {"initial_states": [{grid, settlements}, ...]}
        Seeds are ordered by seed_index 0..4.
        """
        rd = self.get_round(round_id)
        initial_states = []
        for s in sorted(rd.seeds, key=lambda x: x.seed_index):
            initial_states.append({
                "grid": s.init_grid.tolist(),
                "settlements": s.init_settlements,
            })
        return {"initial_states": initial_states}
