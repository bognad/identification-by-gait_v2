import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import DEFAULT_YOLO_MODEL, DEFAULT_LSTM_MODEL, VAL_DIR, LOCAL_STORE_DIR
from core.embedder import GaitEmbedder
from core.features import feature_from_keypoints
from core.vector_store import LocalVectorStore


def main():
    print("feature check...")
    kps = np.zeros((18, 3), dtype=np.float32)
    kps[:, 0] = np.linspace(100, 300, 18)
    kps[:, 1] = np.linspace(100, 500, 18)
    kps[:, 2] = 1.0
    f, debug = feature_from_keypoints(kps)
    assert f.shape == (54,), f.shape
    print("feature:", f.shape, "angles:", len(debug["angles"]))

    video = next(iter(sorted(VAL_DIR.glob("*.mp4"))), None)
    if video is None:
        print("нет val-видео")
        return
    print("video:", video)
    emb = GaitEmbedder(DEFAULT_YOLO_MODEL, DEFAULT_LSTM_MODEL)
    result = emb.process_video(str(video), mode="stats", stride=2, max_frames=120)
    print("sequence:", result.sequence.shape, "embedding:", result.embedding.shape,
          "norm:", float(np.linalg.norm(result.embedding)))

    store = LocalVectorStore(LOCAL_STORE_DIR / "_self_test")
    store.clear()
    store.add(["self"], [result.embedding], [{"name": "self-test", "video": str(video)}])
    hits = store.search(result.embedding, top_k=1)
    print("search:", hits[0]["id"], round(hits[0]["score"], 4))
    assert hits and hits[0]["id"] == "self"

    res_lstm = emb.process_video(str(video), mode="lstm", stride=2, max_frames=120)
    print("lstm embedding:", res_lstm.embedding.shape,
          "norm:", float(np.linalg.norm(res_lstm.embedding)))
    print("SELF TEST OK")


if __name__ == "__main__":
    main()
