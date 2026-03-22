import time
import os
import sys
import json
import logging
import traceback
from pathlib import Path

# Local imports
from utils import make_request
from data_collector import collect_data
from agent import run_agent

# === Logging: write to both console and auto_runner.log ===
LOG_FILE = "logs/auto_runner.log"
root = logging.getLogger()
root.handlers.clear()  # Remove any handlers added by imported modules
root.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
_fh = logging.FileHandler(LOG_FILE, mode="a")
_fh.setFormatter(_fmt)
root.addHandler(_fh)
# stdout is redirected to the log file by nohup, so no StreamHandler needed
log = logging.getLogger("daemon")

DATA_DIR = "data/raw"
MODEL_PATH = "weights/prod/convcnp_yolo.pth"  # Production weights — yolo (temp=0.85, LOO mean 77.16)
PLAYED_ROUNDS_FILE = "played_rounds.txt"

def load_id_set(filepath):
    if not os.path.exists(filepath):
        return set()
    with open(filepath, "r") as f:
        return set(line.strip() for line in f if line.strip())

def append_id(filepath, r_id):
    with open(filepath, "a") as f:
        f.write(f"{r_id}\n")

def load_played_rounds(): return load_id_set(PLAYED_ROUNDS_FILE)
def mark_played(round_id): append_id(PLAYED_ROUNDS_FILE, round_id)

def run_daemon():
    log.info("==================================================")
    log.info("  Astar Island Continuous Improvement Daemon 🚀")
    log.info("==================================================")
    os.makedirs(DATA_DIR, exist_ok=True)
    
    while True:
        try:
            log.info(f"Waking up to check API...")

            # 1. Harvest any newly-finished rounds and retrain if needed
            log.info("1. Harvesting any new finished rounds for continuous learning...")
            rounds = make_request("GET", "rounds")
            if not isinstance(rounds, list):
                log.info("Unexpected API response. Sleeping...")
                time.sleep(60)
                continue

            finished_rounds = [r for r in rounds if r.get("status") != "active"]

            def has_complete_ground_truth(round_id):
                path = Path(DATA_DIR) / f"round_{round_id}.json"
                if not path.exists():
                    return False
                with open(path) as f:
                    d = json.load(f)
                return all(s.get("ground_truth") for s in d.get("seeds", []))

            new_finished = [r["id"] for r in finished_rounds if not has_complete_ground_truth(r["id"])]

            if new_finished:
                log.info(f"-> Found {len(new_finished)} new finished round(s). Collecting and retraining...")
                from data_collector import collect_data
                collect_data(DATA_DIR, limit=None, queries_per_seed=10)
                log.info("2. Retraining Yolo model (temp=0.85, plus-training: cross-seed pairs + obs-subset)...")
                from training.train_yolo import train_yolo
                train_yolo(DATA_DIR, epochs=30, batch_size=4, lr=5e-4, save_path="weights/prod/convcnp_yolo.pth", warm_start=True)
            else:
                log.info("-> No new historic data found. Skipping retraining.")
                
            active_rounds = [r for r in rounds if r.get("status") == "active"]
                
            log.info("3. Checking for new active rounds to play...")
            played = load_played_rounds()
            found_actionable = False
            for ar in active_rounds:
                r_id = ar["id"]
                if r_id not in played:
                    log.info(f"!!! ENGAGING NEW ACTIVE ROUND {ar.get('round_number')} !!!")
                    run_agent(r_id, model_path=MODEL_PATH, budget_per_seed=10)
                    mark_played(r_id)
                    found_actionable = True
                else:
                    log.info(f"-> Active round {ar.get('round_number')} is live, but predictions are already deployed.")
            
            if not found_actionable:
                log.info("-> All current duties fulfilled.")
                
        except Exception as e:
            log.error(f"Error in daemon loop: {e}\n{traceback.format_exc()}")
            
        log.info("Sleeping for 3 minutes before next cycle...")
        time.sleep(180)

if __name__ == "__main__":
    run_daemon()
