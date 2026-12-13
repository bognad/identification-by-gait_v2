from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
LOCAL_STORE_DIR = DATA_DIR / "local_store"

DEFAULT_YOLO_MODEL = MODELS_DIR / "best.pt"
DEFAULT_LSTM_MODEL = MODELS_DIR / "gait_lstm_18.pth"
FEATURE_SCALER = MODELS_DIR / "feature_scaler.npz"

FEATURE_DIM = 54
EMBEDDING_DIM = 128
HIDDEN_DIM = 128
LSTM_LAYERS = 2

DEFAULT_CONF = 0.30
DEFAULT_STRIDE = 2
DEFAULT_IMGSZ = 640
DEFAULT_CENTRAL_ZONE = True
CENTRAL_ZONE_RANGE = (0.25, 0.75)

DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_QDRANT_COLLECTION = "gait_vectors_18"

DATASET_ROOT = PROJECT_ROOT.parent / "soloWork" / "Dataset" / "BULGAKOV" / "Dataset2"
TRAIN_DIR = DATASET_ROOT / "train"
VAL_DIR = DATASET_ROOT / "val"
TRAIN_NPZ = DATA_DIR / "gait_sequences_54_train.npz"
VAL_NPZ = DATA_DIR / "gait_sequences_54_val.npz"
