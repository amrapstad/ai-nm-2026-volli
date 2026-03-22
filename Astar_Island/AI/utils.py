import os
import time
import requests
import numpy as np
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

API_BASE_URL = "https://api.ainm.no/astar-island"

def get_session():
    session = requests.Session()
    token = os.environ.get("ASTAR_TOKEN", "")
    if token:
        # Prevent quotes from bleeding in from the env file just in case
        token = token.strip('"\'')
        # Some APIs prefer "Bearer ", others prefer cookies. Provide both to be completely safe.
        clean_token = token.replace("Bearer ", "")
        session.cookies.set("access_token", clean_token)
        session.headers.update({"Authorization": f"Bearer {clean_token}"})
    return session

def make_request(method, endpoint, **kwargs):
    url = f"{API_BASE_URL}/{endpoint}"
    session = get_session()
    
    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = session.request(method, url, **kwargs)
            if response.status_code == 429:
                # Rate limit (5 req/s as per docs)
                time.sleep((2 ** attempt) * 0.5)
                continue
            response.raise_for_status()
            
            # If 204 No Content, return None
            if response.status_code == 204:
                return None
                
            return response.json()
        except requests.exceptions.HTTPError as e:
            if response.status_code == 429:
                time.sleep((2 ** attempt) * 0.5)
                continue
            print(f"HTTPError on {url}: {e}")
            print(f"Response body: {response.text}")
            raise
    raise Exception(f"Max retries exceeded for {url}")

def fetch_round(round_id: str):
    """
    Returns initial grid and start settlements for all 5 seeds.
    """
    return make_request("GET", f"rounds/{round_id}")

def simulate(round_id: str, seed_index: int, x: int, y: int, w: int, h: int):
    """
    Executes a simulation sample inside the viewport.
    Max viewport size is 15x15.
    Returns: viewport end grid + settlement stats.
    """
    payload = {
        "round_id": round_id,
        "seed_index": seed_index,
        "viewport_x": x,
        "viewport_y": y,
        "viewport_w": w,
        "viewport_h": h,
    }
    return make_request("POST", "simulate", json=payload)

def fetch_analysis(round_id: str, seed_index: int):
    """
    Returns ground truth distribution (usually HxWx6).
    """
    return make_request("GET", f"analysis/{round_id}/{seed_index}")

def submit_prediction(round_id: str, seed_index: int, predictions: np.ndarray):
    """
    Predictions shape should be (40, 40, 6) usually.
    Ensures safe constraints: no 0 probabilities, sums to 1.
    """
    p = np.maximum(predictions, 0.01)
    p = p / p.sum(axis=-1, keepdims=True)
    
    payload = {
        "round_id": round_id,
        "seed_index": seed_index,
        "prediction": p.tolist()
    }
    return make_request("POST", "submit", json=payload)

def one_hot_encode(grid, num_classes=6):
    """
    Encode a 2D grid into a 3D one-hot tensor.

    Maps terrain IDs to 6 prediction classes:
      - IDs 0, 10 (Ocean), 11 (Plains) → class 0 (Empty)
      - IDs 1-5 → classes 1-5 (unchanged)

    This matches the official A* Island specification where Ocean, Plains,
    and Empty all map to class 0 in predictions.
    """
    grid = np.array(grid)

    # Remap internal terrain codes to 6 prediction classes
    remapped = grid.copy()
    remapped[grid == 10] = 0  # Ocean → Empty (class 0)
    remapped[grid == 11] = 0  # Plains → Empty (class 0)

    shape = remapped.shape
    one_hot = np.zeros((shape[0], shape[1], num_classes))
    for i in range(num_classes):
        one_hot[:, :, i] = (remapped == i)
    return one_hot

def encode_observation_with_settlements(grid, settlements, w=15, h=15):
    """
    Returns an 11-channel tensor: 6 for terrain logic, 5 for settlements.
    Channels: 0-5 (terrain), 6: Pop, 7: Food, 8: Wealth, 9: Defense, 10: Tech
    """
    terrain_tensor = one_hot_encode(grid, 6) # (15, 15, 6)
    
    settlement_tensor = np.zeros((h, w, 5))
    if settlements:
        for s in settlements:
            sx, sy = s.get("x", 0), s.get("y", 0)
            if 0 <= sx < w and 0 <= sy < h:
                settlement_tensor[sy, sx, 0] = s.get("population", 0) / 100.0 # scale
                settlement_tensor[sy, sx, 1] = s.get("food", 0) / 100.0
                settlement_tensor[sy, sx, 2] = s.get("wealth", 0) / 100.0
                settlement_tensor[sy, sx, 3] = s.get("defense", 0) / 100.0
                settlement_tensor[sy, sx, 4] = s.get("tech", 0) / 10.0
                
    combined = np.concatenate([terrain_tensor, settlement_tensor], axis=-1)
    return combined
