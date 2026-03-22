import os
from pathlib import Path

TRAINED_ROUNDS_FILE = "trained_rounds.txt"
DATA_DIR = "data/raw"

def load_id_set(filepath):
    if not os.path.exists(filepath):
        return set()
    with open(filepath, "r") as f:
        return set(line.strip() for line in f if line.strip())

def append_id(filepath, r_id):
    with open(filepath, "a") as f:
        f.write(f"{r_id}\n")

def load_trained_rounds():
    return load_id_set(TRAINED_ROUNDS_FILE)

def mark_trained(round_id):
    append_id(TRAINED_ROUNDS_FILE, round_id)

def get_collected_rounds():
    collected = set()
    if not os.path.exists(DATA_DIR):
        return collected
    for f in Path(DATA_DIR).glob("*.json"):
        collected.add(f.stem.replace("round_", ""))
    return collected

def enforce_sync_and_train():
    """
    Standard check enforced before ANY script (testing, training, predicting) executes.
    1. Fetches all finished rounds from API.
    2. Downloads any missing ones.
    3. Retrains the overall model if there's any discrepancy in the ledger.
    """
    print("\n[GLOBAL SYNC] Executing strict pre-flight data sync...")
    
    # Imports inside function to prevent circular dependency loops
    from data_collector import collect_data
    from training.train_optionC import train_optionC

    collect_data(DATA_DIR, limit=None, queries_per_seed=10)

    collected_rounds = get_collected_rounds()
    trained_rounds = load_trained_rounds()

    untrained_rounds = collected_rounds - trained_rounds

    if len(untrained_rounds) > 0:
        print(f"[GLOBAL SYNC] Found {len(untrained_rounds)} downloaded round(s) that are untrained!")
        print("[GLOBAL SYNC] Initiating forced neural network retraining phase...")
        train_optionC(DATA_DIR, epochs=10, batch_size=4,
                      save_path="weights/prod/convcnp_optionC.pth", warm_start=True)

        for r_id in untrained_rounds:
            mark_trained(r_id)
        print(f"[GLOBAL SYNC] Successfully registered {len(untrained_rounds)} rounds into trained_rounds.txt!")
    else:
        print("[GLOBAL SYNC] Ledger Verified: Model is 100% up-to-date with API.\n")
