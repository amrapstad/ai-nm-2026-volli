import os
import argparse
import random
import torch
import time
import numpy as np
from tqdm import tqdm
from models.model_optionC import ConvCNP_C, compute_mechanic_features  # Option C: ConvCNP + mechanic features
from utils import fetch_round, simulate, submit_prediction, one_hot_encode, make_request, encode_observation_with_settlements

def get_entropy_map(preds):
    """ preds: (40, 40, 6) tensor or array """
    p = np.clip(preds, 1e-8, 1.0)
    return -np.sum(p * np.log(p), axis=-1)

import scipy.signal

def select_best_viewport(entropy_map, w=15, h=15):
    """ Find the 15x15 window with maximum entropy sum using fast 2D convolution """
    kernel = np.ones((h, w))
    # Convolution is identical to a sliding window sum when kernel is all ones
    conv_result = scipy.signal.convolve2d(entropy_map, kernel, mode='valid')
    
    # convolve2d with 'valid' returns top-left coords exactly matching our allowed bounds
    best_y, best_x = np.unravel_index(np.argmax(conv_result), conv_result.shape)
    
    return int(best_x), int(best_y)


def load_model_weights(model, model_path, device):
    state_dict = torch.load(model_path, map_location=device)

    if any(key.startswith("multitask_model.") for key in state_dict):
        model.load_state_dict(state_dict)
        return

    if hasattr(model, "multitask_model"):
        model.multitask_model.load_state_dict(state_dict)
        return

    model.load_state_dict(state_dict)

def run_agent(round_id_input, model_path="weights/prod/convcnp_optionC.pth", budget_per_seed=10, force=False, model_temperature=1.0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from {model_path} onto {device}...")
    
    # Check if round_id_input is an integer/short string, convert to UUID
    try:
        r_list = make_request("GET", "rounds")
        if isinstance(r_list, list):
            for r in r_list:
                if str(r.get("round_number")) == str(round_id_input):
                    print(f"Resolved Round {round_id_input} -> UUID {r['id']}")
                    round_id_input = r["id"]
                    break
    except Exception as e:
        print(f"Failed to fetch round list to resolve ID: {e}")
        
    round_id = round_id_input

    submitted_seed_indexes = set()
    remaining_queries = None

    # Training data accumulator — saves viewport observations for future retraining
    DATA_DIR = "data/raw"
    os.makedirs(DATA_DIR, exist_ok=True)
    training_file = os.path.join(DATA_DIR, f"round_{round_id}.json")
    training_data = {"round_id": round_id, "seeds": []}

    try:
        submitted = make_request("GET", f"my-predictions/{round_id}")
        if isinstance(submitted, list):
            submitted_seed_indexes = {
                int(item["seed_index"])
                for item in submitted
                if "seed_index" in item
            }
    except Exception as e:
        print(f"Failed to fetch existing predictions: {e}")

    try:
        my_rounds = make_request("GET", "my-rounds")
        if isinstance(my_rounds, list):
            round_summary = next((r for r in my_rounds if r.get("id") == round_id), None)
            if round_summary:
                remaining_queries = max(0, int(round_summary.get("queries_max", 0)) - int(round_summary.get("queries_used", 0)))
    except Exception as e:
        print(f"Failed to fetch query budget: {e}")

    
    model = ConvCNP_C().to(device)
    if os.path.exists(model_path):
        load_model_weights(model, model_path, device)
        print("Model weights loaded successfully.")
    else:
        print("WARNING: Model file not found. Running with untrained weights!")
    model.eval()

    print(f"Fetching initial data for round {round_id}...")
    try:
        r_data = fetch_round(round_id)
    except Exception as e:
        print(f"Failed to fetch round API: {e}")
        return
        
    seeds_info = r_data.get("initial_states", [])
    if force:
        submitted_seed_indexes = set()
        print("  --force: ignoring existing submissions, will resubmit all seeds.")

    seeds_to_process = [
        (s_idx, seed_info)
        for s_idx, seed_info in enumerate(seeds_info)
        if s_idx not in submitted_seed_indexes
    ]

    if not seeds_to_process:
        print("All seeds already have submitted predictions. Nothing to do.")
        return

    if force:
        # Resubmit using saved observations only — no new queries consumed
        query_budgets = [0] * len(seeds_to_process)
    elif remaining_queries is None:
        query_budgets = [budget_per_seed] * len(seeds_to_process)
    else:
        base_budget = remaining_queries // len(seeds_to_process)
        extra = remaining_queries % len(seeds_to_process)
        query_budgets = [
            base_budget + (1 if idx < extra else 0)
            for idx in range(len(seeds_to_process))
        ]

    print(
        f"Seeds remaining: {[s_idx for s_idx, _ in seeds_to_process]} | "
        f"Remaining queries: {remaining_queries if remaining_queries is not None else 'unknown'} | "
        f"Budgets: {query_budgets}"
    )

    # The simulation environment typically has 5 seeds per round
    for (s_idx, seed_info), seed_budget in zip(seeds_to_process, query_budgets):
        print(f"--- Processing Seed {s_idx} ---")

        init_grid = seed_info.get("grid", np.zeros((40,40)))
        init_tensor = torch.tensor(one_hot_encode(init_grid), dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)
        mech_tensor = torch.tensor(compute_mechanic_features(np.array(init_grid)), dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)

        obs_patches = []
        obs_pos = []
        saved_observations = []  # Raw data for training

        # In force/resubmit mode, replay saved observations instead of querying
        if seed_budget == 0 and os.path.exists(training_file):
            import json as _json
            try:
                with open(training_file) as _f:
                    _saved = _json.load(_f)
                for _sd in _saved.get("seeds", []):
                    if _sd.get("seed_index") == s_idx:
                        for _obs in _sd.get("observations", []):
                            _v = _obs["viewport"]
                            _g = np.array(_obs["result"].get("grid", np.zeros((15,15))))
                            _s = _obs["result"].get("settlements", [])
                            _pt = torch.tensor(encode_observation_with_settlements(_g, _s, _v["w"], _v["h"]), dtype=torch.float32).permute(2,0,1)
                            obs_patches.append(_pt)
                            obs_pos.append([_v["x"], _v["y"]])
                        saved_observations = _sd.get("observations", [])
                        break
                print(f"  Replaying {len(saved_observations)} saved observations for seed {s_idx}.")
            except Exception as _e:
                print(f"  Could not load saved observations ({_e}), proceeding with no context.")

        query_coords = [(0,0), (13,0), (25,0), (0,13), (13,13), (25,13), (0,25), (13,25), (25,25), (12,12)]

        for step in tqdm(range(seed_budget), desc=f"Agent Queries Seed {s_idx}"):
            if step < len(query_coords):
                x, y = query_coords[step]
            else:
                x = random.randint(0, max(0, 40 - 15))
                y = random.randint(0, max(0, 40 - 15))

            try:
                sim_res = simulate(round_id, s_idx, x, y, 15, 15)
                res_grid = sim_res.get("grid", np.zeros((15,15)))
                res_settlements = sim_res.get("settlements", [])
                patch_tensor = torch.tensor(encode_observation_with_settlements(res_grid, res_settlements, 15, 15), dtype=torch.float32).permute(2, 0, 1)
                obs_patches.append(patch_tensor)
                obs_pos.append([x, y])
                # Save raw viewport data for future training
                saved_observations.append({
                    "viewport": {"x": x, "y": y, "w": 15, "h": 15},
                    "result": sim_res
                })
                time.sleep(0.25)
            except Exception as e:
                print(f"  Query failed: {e}")
                time.sleep(0.25)
                continue

        # Accumulate training data for this seed
        training_data["seeds"].append({
            "seed_index": s_idx,
            "initial_info": seed_info,
            "observations": saved_observations,
            "ground_truth": None  # Filled in after round completes
        })

        # ── Final Prediction (priority stack, applied lowest→highest) ────────
        # Priority 3: historical marginal prior      (base fallback)
        # Priority 2: Option C neural model          (overrides all 1600 cells)
        # Priority 1: Mountain viewport override     (100% deterministic — never changes)
        # Floor:      0.01 on every class everywhere (prevents infinite KL)
        # --------------------------------------------------------------------
        print("  Building prediction map...")

        # Priority 3 base: historical marginal distribution across all rounds
        # Empty~75%, Forest~17%, Settlement~5%, Mountain~2%, Port~1%, Ruin~1%
        MARGINAL = np.array([0.75, 0.05, 0.01, 0.01, 0.17, 0.01], dtype=np.float32)
        final_preds = np.tile(MARGINAL, (40, 40, 1))

        # Priority 2: Option C neural model — overrides marginal for all cells
        try:
            with torch.no_grad():
                if len(obs_patches) > 0:
                    patches_t = torch.stack(obs_patches).unsqueeze(0).to(device)
                    pos_t = torch.tensor(obs_pos, dtype=torch.float32).unsqueeze(0).to(device)
                else:
                    patches_t = None
                    pos_t = None
                model_preds = model(init_tensor, patches_t, pos_t,
                                    mechanic_features=mech_tensor,
                                    temperature=model_temperature).squeeze(0).permute(1, 2, 0).cpu().numpy()
            final_preds = model_preds.copy()
            print(f"  Option C model prediction applied to all 1600 cells.")
        except Exception as e:
            print(f"  Model failed ({e}), using marginal prior for all cells.")

        # Priority 1: viewport overrides — deterministic terrain classes.
        # Mountain (tid=5): guaranteed 100% Mountain in GT — never changes.
        # Ocean   (tid=10): guaranteed 100% Empty in GT  — ocean cells are
        #   always empty in every seed across all 18 training rounds (0 exceptions).
        mountain_overrides = 0
        ocean_overrides = 0
        for ob in saved_observations:
            vp = ob["viewport"]
            x, y, w, h = vp["x"], vp["y"], vp["w"], vp["h"]
            grid = np.array(ob["result"].get("grid", []))
            if grid.size == 0:
                continue
            for row in range(min(h, grid.shape[0])):
                for col in range(min(w, grid.shape[1])):
                    map_r, map_c = y + row, x + col
                    if map_r >= 40 or map_c >= 40:
                        continue
                    tid = int(grid[row, col])
                    if tid == 5:   # Mountain — guaranteed 100% Mountain in GT
                        p = np.ones(6, dtype=np.float32) * 0.01
                        p[5] = 0.94
                        final_preds[map_r, map_c] = p
                        mountain_overrides += 1
                    elif tid == 10:  # Ocean — guaranteed 100% Empty in GT
                        p = np.ones(6, dtype=np.float32) * 0.002
                        p[0] = 0.99
                        final_preds[map_r, map_c] = p
                        ocean_overrides += 1

        print(f"  Mountain overrides from viewports: {mountain_overrides} cells.")
        print(f"  Ocean overrides from viewports:    {ocean_overrides} cells.")

        # Floor: enforce minimum 0.01 on every class, then renormalize
        final_preds = np.maximum(final_preds, 0.01)
        final_preds /= final_preds.sum(axis=-1, keepdims=True)

        print("  Submitting prediction...")
        try:
            submit_prediction(round_id, s_idx, final_preds)
            print("  Submission successful!")
        except Exception as e:
            print(f"  Submission failed: {e}")

    # Save viewport observations to training data file
    if training_data["seeds"]:
        import json
        with open(training_file, "w") as f:
            json.dump(training_data, f)
        total_obs = sum(len(s["observations"]) for s in training_data["seeds"])
        print(f"Saved {total_obs} viewport observations to {training_file}")

if __name__ == "__main__":
    from sync_manager import enforce_sync_and_train
    enforce_sync_and_train()
    
    parser = argparse.ArgumentParser()
    parser.add_argument("round_id", type=str, help="The Round ID to play")
    parser.add_argument("--model", type=str, default="weights/prod/convcnp_optionC.pth", help="Path to weights")
    parser.add_argument("--budget", type=int, default=10, help="Queries per seed")
    parser.add_argument("--force", action="store_true", help="Resubmit using saved observations (no new queries)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Model softmax temperature (default 1.0; yolo uses 0.85)")
    args = parser.parse_args()

    run_agent(args.round_id, args.model, args.budget, force=args.force, model_temperature=args.temperature)
