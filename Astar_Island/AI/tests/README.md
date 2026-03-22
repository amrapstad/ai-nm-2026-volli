# A* Island Test Environment

Comprehensive offline simulation of the live API.
No network calls — uses the 17 stored rounds as the test oracle.

---

## Structure

```
tests/
├── sim_env/                   Simulated API layer
│   ├── data_loader.py         Loads all data/raw/*.json files
│   ├── scoring.py             Exact tournament scoring (entropy-weighted KL)
│   ├── viewport_sim.py        Generates viewport results from GT distributions
│   └── api_simulator.py       Drop-in replacement for utils.py API calls
│
├── benchmark/                 Evaluation harnesses
│   ├── model_evaluator.py     LOO model scoring + baselines
│   ├── strategy_evaluator.py  Viewport query strategy comparison
│   └── run_benchmark.py       Main CLI entry point
│
└── results/                   Saved JSON reports (auto-generated)
```

---

## Quick Start

```bash
cd Astar_Island/AI
source venv/bin/activate

# See dataset summary + baseline scores
python tests/benchmark/run_benchmark.py --mode dataset

# Quick sanity check: Option C on round 1
python tests/benchmark/run_benchmark.py --mode quick --model optionC --round 1

# Full LOO evaluation of Option C
python tests/benchmark/run_benchmark.py --mode loo --model optionC --budget 10

# Compare all models side-by-side
python tests/benchmark/run_benchmark.py --mode loo --model all --budget 10

# Compare viewport query strategies
python tests/benchmark/run_benchmark.py --mode strategy --model optionC

# Find optimal 5-viewport query positions
python tests/benchmark/run_benchmark.py --mode best_positions --k 5

# Full sweep: everything
python tests/benchmark/run_benchmark.py --mode full
```

---

## Scoring

The exact tournament metric is:

```
score = 100 × exp(-3 × KL_entropy_weighted)
```

where:
```
KL_ew = Σ_i H(p_i) × KL(p_i ∥ q_i) / Σ_i H(p_i)
```

- **p** = GT distribution, **q** = predicted distribution
- Cells with high GT entropy (uncertain terrain) are weighted more
- Mountain cells always have H=0 → automatically excluded
- Floor of 0.01 per class is applied before scoring (matches live API)

Reference scores:
| Predictor             | Mean Score | Notes                          |
|-----------------------|------------|--------------------------------|
| Marginal prior        | ~25        | No spatial info, no viewports  |
| Initial grid          | ~29-35     | Static terrain as proxy        |
| Option C (10 queries) | ~60-85     | Depends on round               |

---

## Viewport Simulation

When the live API is called with `POST /simulate`, it runs the actual
game simulation for year 50. The simulator replicates this by:

1. **Stored observations** (if available): returns the real API response
   recorded during live play — exact fidelity.
2. **GT-sampled** (default): samples terrain type at each cell from the
   GT probability distribution — stochastic, matches real behaviour.
3. **GT-argmax**: uses the MAP estimate — deterministic, for reproducibility.

```python
# Stochastic (realistic)
sim = RoundSimulator(round_data, mode="sample", rng_seed=42)

# Deterministic (reproducible)
sim = RoundSimulator(round_data, mode="argmax", rng_seed=42)
```

---

## API Simulator as Context Manager

The `SimulatedAPI` patches `utils.py` so agent code runs unchanged:

```python
from tests.sim_env.data_loader import DataLoader
from tests.sim_env.api_simulator import SimulatedAPI

loader = DataLoader().load()
test_round = loader.rounds[0]

with SimulatedAPI(loader, active_round_id=test_round.round_id) as api:
    # This calls agent.py but all HTTP goes to our simulator
    from agent import run_agent
    run_agent(test_round.round_id, model_path="weights/convcnp_optionC.pth")

# Inspect results
api.print_results_table()
```

---

## Dataset

17 rounds loaded, 80 seeds with ground truth, 250 total viewport observations.

| Stat                      | Value  |
|---------------------------|--------|
| Rounds                    | 17     |
| Seeds with GT             | 80     |
| Rounds with real obs      | 5      |
| Total viewport obs        | 250    |
| Terrain classes           | 6      |
| Map size                  | 40×40  |
| Max queries per round     | 50     |
