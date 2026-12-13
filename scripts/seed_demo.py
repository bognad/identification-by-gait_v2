import sys
from pathlib import Path
from uuid import uuid4

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import VAL_DIR, VAL_NPZ, DEFAULT_YOLO_MODEL, DEFAULT_LSTM_MODEL, LOCAL_STORE_DIR
from core.embedder import GaitEmbedder
from core.vector_store import LocalVectorStore


def main():
    data = np.load(VAL_NPZ, allow_pickle=True)
    sequences = list(data["sequences"])
    labels = [str(x) for x in data["labels"]]
    videos = sorted(VAL_DIR.glob("*.mp4"))
    if len(videos) != len(sequences):
        raise RuntimeError(f"Несовпадение: видео={len(videos)}, последовательностей={len(sequences)}")

    embedder = GaitEmbedder(DEFAULT_YOLO_MODEL, DEFAULT_LSTM_MODEL)
    stats = LocalVectorStore(Path(LOCAL_STORE_DIR) / "stats")
    lstm = LocalVectorStore(Path(LOCAL_STORE_DIR) / "lstm")
    stats.clear()
    lstm.clear()

    for video, label, seq in zip(videos, labels, sequences):
        e_stats = embedder.embed_sequence(seq, mode="stats")
        e_lstm = embedder.embed_sequence(seq, mode="lstm")
        common = {
            "name": f"{label} / {video.stem}",
            "description": "demo val",
            "video": str(video),
            "created": "seed",
        }
        stats.add([uuid4().hex], [e_stats], [{**common, "mode": "stats"}])
        lstm.add([uuid4().hex], [e_lstm], [{**common, "mode": "lstm"}])
        print("added", video.name)

    print("stats:", stats.count(), "lstm:", lstm.count())


if __name__ == "__main__":
    main()
