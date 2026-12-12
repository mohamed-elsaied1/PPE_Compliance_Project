from pathlib import Path
import torch

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

SRC_DIR = PROJECT_DIR / "src"
DATASETS_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"
CONFIGS_DIR = PROJECT_DIR / "configs"

# ==========================================
# MODEL PATHS
# ==========================================

PPE_MODEL_PATH = (
    PROJECT_DIR
    / "experiments"
    / "yolov8n_ppe_stable"
    / "weights"
    / "best.pt"
)

POSE_MODEL_PATH = (
    PROJECT_DIR
    / "notebooks"
    / "yolov8n-pose.pt"
)

# ==========================================
# DETECTION SETTINGS
# ==========================================

DEVICE = 0 if torch.cuda.is_available() else "cpu"

PPE_CONFIDENCE = 0.25
POSE_CONFIDENCE = 0.25

IMAGE_SIZE = 640

# ==========================================
# PPE CLASS DEFINITIONS
# ==========================================

CLASS_NAMES = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "Person",
    6: "no_helmet",
    7: "no_goggle",
    8: "no_gloves",
    9: "no_boots",
    10: "forklift",
    11: "no_vest"
}

PPE_CLASSES = {
    "helmet": (0, 6),
    "gloves": (1, 8),
    "vest": (2, 11),
    "boots": (3, 9),
    "goggles": (4, 7)
}

PERSON_CLASS_ID = 5
FORKLIFT_CLASS_ID = 10

# ==========================================
# TRACKING SETTINGS
# ==========================================

TRACKER = "bytetrack.yaml"

# ==========================================
# TEMPORAL VOTING SETTINGS
# ==========================================

MIN_EVIDENCE = 5
DECISION_THRESHOLD = 0.70

# ==========================================
# OUTPUT DIRECTORIES
# ==========================================

OUTPUT_IMAGES_DIR = RESULTS_DIR / "images"
OUTPUT_VIDEOS_DIR = RESULTS_DIR / "videos"
OUTPUT_REPORTS_DIR = RESULTS_DIR / "reports"

for directory in [
    OUTPUT_IMAGES_DIR,
    OUTPUT_VIDEOS_DIR,
    OUTPUT_REPORTS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)
