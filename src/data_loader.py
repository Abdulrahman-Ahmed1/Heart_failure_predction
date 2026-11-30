from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "RawData" / "heart.csv"

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)
