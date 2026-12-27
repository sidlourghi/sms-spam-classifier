"""Project paths and fixed constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
# Newer English messages: a test of the finished model, and a retraining experiment that
# was not adopted. The models in the app never learnt from them.
EXTERNAL_DIR = RAW_DIR / "external"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"
# Messages labelled by the user in the app. Git ignores everything in data/.
LABELLED_FILE = ROOT / "data" / "own" / "labelled.csv"
# Copies of the models that also learnt from those labels.
PERSONAL_DIR = ROOT / "data" / "own" / "models"
RAW_FILE = RAW_DIR / "SMSSpamCollection"

SEED = 42
MIN_PRECISION = 0.98

# The simplicity rule in selection.py picks Naive Bayes. It was overridden after
# seeing validation results and before the test split was opened.
FINAL_MODEL = "linear_svm"
FINAL_MODEL_REASON = (
    "Highest validation recall at precision >= 0.98. The rule's 2-message slack "
    "was too wide: on out-of-fold training scores at the validation thresholds, "
    "Naive Bayes caught fewer spam than the linear SVM. Decided before testing."
)
MODEL_PATH = MODELS_DIR / "final.joblib"
# Chosen by reading similar pairs before any modelling; see DATA.md.
NEAR_DUPLICATE_THRESHOLD = 0.75
RESIDUAL_LEVELS = (0.6, 0.7)
