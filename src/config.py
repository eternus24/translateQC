import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

MODEL_PATH = os.path.join(PROCESSED_DATA_DIR, "best_model.h5")
SCALER_PATH = os.path.join(PROCESSED_DATA_DIR, "scaler.pkl")

RANDOM_SEED = 42