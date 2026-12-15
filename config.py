"""Shared paths and constants for the Drug Discovery (HIV activity) project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "HIV.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 3
N_MORGAN_BITS = 128          # folded Morgan (ECFP4) fingerprint length
MORGAN_RADIUS = 2

# Class-balancing strategy (applied ONLY on training folds, never on test data)
SMOTE_RATIO = 0.20           # minority/majority after SMOTE
UNDER_RATIO = 0.50           # minority/majority after random under-sampling

for p in (DATA_PROCESSED, REPORTS, FIGURES, MODELS):
    p.mkdir(parents=True, exist_ok=True)
