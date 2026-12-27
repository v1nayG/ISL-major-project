"""Central configuration for Real-Time ISL Detection and Recognition."""

from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
STATIC_DATA_DIR = DATA_DIR / "static"
DYNAMIC_DATA_DIR = DATA_DIR / "dynamic"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Model & label map paths
STATIC_MODEL_PATH = MODELS_DIR / "static_model.keras"
STATIC_LABELS_PATH = MODELS_DIR / "static_labels.json"
DYNAMIC_MODEL_PATH = MODELS_DIR / "dynamic_model.keras"
DYNAMIC_LABELS_PATH = MODELS_DIR / "dynamic_labels.json"

# Multi-sign-language registry (each backed by its own dataset & trained model)
SIGN_LANGUAGES = {
    "isl": {
        "name": "Indian Sign Language (ISL)",
        "short": "ISL",
        "static_model": STATIC_MODEL_PATH,
        "static_labels": STATIC_LABELS_PATH,
        "dynamic_model": DYNAMIC_MODEL_PATH,
        "dynamic_labels": DYNAMIC_LABELS_PATH,
        "static_data": STATIC_DATA_DIR,
        "dynamic_data": DYNAMIC_DATA_DIR,
        "static_prefix": "static",
        "dynamic_prefix": "dynamic",
        "default_output_lang": "hi",
    },
    "marathi": {
        "name": "Marathi / Devanagari Sign Language (मराठी / हिन्दी)",
        "short": "Marathi SL",
        "static_model": MODELS_DIR / "marathi" / "static_model.keras",
        "static_labels": MODELS_DIR / "marathi" / "static_labels.json",
        "dynamic_model": None,
        "dynamic_labels": None,
        "static_data": DATA_DIR / "languages" / "marathi" / "static",
        "dynamic_data": None,
        "static_prefix": "marathi_static",
        "dynamic_prefix": None,
        "default_output_lang": "mr",
    },
    "asl": {
        "name": "American Sign Language (ASL)",
        "short": "ASL",
        "static_model": MODELS_DIR / "asl" / "static_model.keras",
        "static_labels": MODELS_DIR / "asl" / "static_labels.json",
        "dynamic_model": None,
        "dynamic_labels": None,
        "static_data": DATA_DIR / "languages" / "asl" / "static",
        "dynamic_data": None,
        "static_prefix": "asl_static",
        "dynamic_prefix": None,
        "default_output_lang": "en",
    },
}


def get_available_sign_languages() -> dict:
    """Return subset of SIGN_LANGUAGES that have at least one trained model on disk."""
    available = {}
    for key, spec in SIGN_LANGUAGES.items():
        has_static = bool(
            spec["static_model"]
            and Path(spec["static_model"]).exists()
            and spec["static_labels"]
            and Path(spec["static_labels"]).exists()
        )
        has_dynamic = bool(
            spec["dynamic_model"]
            and Path(spec["dynamic_model"]).exists()
            and spec["dynamic_labels"]
            and Path(spec["dynamic_labels"]).exists()
        )
        if has_static or has_dynamic:
            available[key] = {**spec, "has_static": has_static, "has_dynamic": has_dynamic}
    return available

# Ensure runtime directories exist
for _d in (STATIC_DATA_DIR, DYNAMIC_DATA_DIR, MODELS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Reproducibility
RANDOM_SEED = 42

# Camera settings
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# MediaPipe Hands settings
MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.45
HAND_CARRYOVER_FRAMES = 3  # Brief carry-over during hand overlap

# Feature vector layout (131-D float32)
# [left_hand (21*3=63), right_hand (21*3=63), left_present, right_present, wrist_dx, wrist_dy, wrist_dz]
NUM_HANDS = 2
LANDMARKS_PER_HAND = 21
COORDS_PER_LANDMARK = 3
HAND_VEC_SIZE = LANDMARKS_PER_HAND * COORDS_PER_LANDMARK  # 63
BOTH_HANDS_SIZE = NUM_HANDS * HAND_VEC_SIZE               # 126
INTER_HAND_FEATURES = 5                                   # 2 flags + 3 inter-wrist deltas
FEATURE_DIM = BOTH_HANDS_SIZE + INTER_HAND_FEATURES       # 131

# Dynamic sequence settings
SEQ_LEN = 30
HAND_LOSS_RESET_FRAMES = 5
MOTION_THRESHOLD = 0.032  # Mean per-frame delta required to trigger dynamic inference

# Prediction smoothing & dwell-time commit
CONF_THRESHOLD = 0.65
EMA_ALPHA = 0.55
DWELL_SECONDS = 0.45
COOLDOWN_SECONDS = 0.85

# Default vocabularies
STATIC_LABELS = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + [str(d) for d in range(1, 10)]
DYNAMIC_DEFAULT_WORDS = [
    "HELLO",
    "THANK_YOU",
    "PLEASE",
    "SORRY",
    "YES",
    "NO",
    "HELP",
    "WATER",
    "FOOD",
    "GOOD",
    "NAME",
    "STOP",
]

# Data collection defaults
STATIC_SAMPLES_PER_CLASS = 100
DYNAMIC_CLIPS_PER_CLASS = 30
COUNTDOWN_SECONDS = 2.0

# Training defaults
TEST_SIZE = 0.15
VAL_SIZE = 0.15
STATIC_EPOCHS = 60
STATIC_BATCH_SIZE = 32
DYNAMIC_EPOCHS = 80
DYNAMIC_BATCH_SIZE = 16
LEARNING_RATE = 1e-3
