import os
import json
import random
import argparse
from pathlib import Path
from tqdm import tqdm
from utils import make_request, fetch_round, simulate, fetch_analysis

def collect_data(out_dir, limit=None, queries_per_seed=10):
    os.makedirs(out_dir, exist_ok=True)
    
    print("Fetching available rounds...")
    try:
        rounds_data = make_request("GET", "rounds")
        # Extract valid round IDs (skipping active ones to avoid scraping an ongoing round as GT might not exist)
        # Or just take all available 'finished'/'archived' rounds
        if isinstance(rounds_data, list):
            valid_rounds = [r["id"] for r in rounds_data if "id" in r and r.get("status") != "active"]
        else:
            print(f"Unexpected /rounds response: {rounds_data}")
            valid_rounds = []
            
        if limit:
            valid_rounds = valid_rounds[:limit]
            
    except Exception as e:
        print(f"Failed to fetch rounds list from API: {e}")
        return
        
    for round_id_str in tqdm(valid_rounds, desc="Collecting Rounds"):
        out_path = Path(out_dir) / f"round_{round_id_str}.json"

        # Load existing data if present (may have viewport observations from inference)
        if out_path.exists():
            with open(out_path) as f:
                round_dataset = json.load(f)
            # Check if ground truth is already filled in for all seeds
            all_have_gt = all(s.get("ground_truth") for s in round_dataset.get("seeds", []))
            if all_have_gt:
                print(f"Round {round_id_str} already complete, skipping.")
                continue
            print(f"Round {round_id_str} exists but missing ground truth — filling in...")
        else:
            print(f"Collecting round {round_id_str} (no existing data)...")
            try:
                r_data = fetch_round(round_id_str)
            except Exception as e:
                print(f"Skipping round {round_id_str}: {e}")
                continue

            seeds_info = r_data.get("initial_states", [])
            round_dataset = {
                "round_id": round_id_str,
                "seeds": [
                    {
                        "seed_index": s_idx,
                        "initial_info": seed_info,
                        "observations": [],
                        "ground_truth": None
                    }
                    for s_idx, seed_info in enumerate(seeds_info)
                ]
            }

        # Fill in ground truth for seeds that are missing it
        for seed_data in round_dataset["seeds"]:
            s_idx = seed_data["seed_index"]
            if seed_data.get("ground_truth"):
                continue
            try:
                gt_data = fetch_analysis(round_id_str, s_idx)
                seed_data["ground_truth"] = gt_data
                obs_count = len(seed_data.get("observations", []))
                print(f"  Seed {s_idx}: ground truth added ({obs_count} observations retained)")
            except Exception as e:
                print(f"  Failed to fetch ground truth for seed {s_idx}: {e}")

        with open(out_path, "w") as f:
            json.dump(round_dataset, f)
        print(f"Saved {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10, help="Max rounds to collect")
    parser.add_argument("--out", type=str, default="data/raw")
    parser.add_argument("--queries", type=int, default=10, help="Queries per seed")
    args = parser.parse_args()
    
    collect_data(args.out, args.limit, args.queries)
