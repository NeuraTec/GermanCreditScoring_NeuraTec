from pathlib import Path
import numpy as np
from sklearn.metrics import make_scorer, fbeta_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
f2_scorer = make_scorer(fbeta_score, beta=2, zero_division=0)
