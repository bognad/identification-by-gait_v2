import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import DEFAULT_CONF, DEFAULT_IMGSZ, DEFAULT_STRIDE, DEFAULT_YOLO_MODEL, DEFAULT_LSTM_MODEL, MODELS_DIR
from core.dataset import person_label
from core.embedder import GaitEmbedder


def process_dir(embedder: GaitEmbedder, directory: Path, stride: int, conf: float,
                central_zone: bool, limit: int | None = None):
    videos = sorted(directory.glob("*.mp4"))
    if limit:
        videos = videos[:limit]
    seqs, labels = [], []
    started = time.perf_counter()
    for n, video in enumerate(videos, 1):
        t0 = time.perf_counter()
        try:
            seq, used, total, _ = embedder.extract_sequence(
                video, stride=stride, conf_thr=conf, central_zone=central_zone,
                progress_cb=None,
            )
        except Exception as exc:
            print(f"[{n}/{len(videos)}] SKIP {video.name}: {exc}")
            continue
        seqs.append(seq)
        labels.append(person_label(video))
        print(f"[{n}/{len(videos)}] {video.name}: used={used}/{total}, shape={seq.shape}, "
              f"{time.perf_counter() - t0:.1f}s")
    print(f"Итого: {len(seqs)} последовательностей за {time.perf_counter() - started:.1f}s")
    return seqs, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--val-dir", default=None)
    parser.add_argument("--output-train", default="data/gait_sequences_54_train.npz")
    parser.add_argument("--output-val", default="data/gait_sequences_54_val.npz")
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--no-central-zone", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--yolo", default=str(DEFAULT_YOLO_MODEL))
    parser.add_argument("--lstm", default=str(DEFAULT_LSTM_MODEL))
    args = parser.parse_args()

    embedder = GaitEmbedder(args.yolo, args.lstm, imgsz=DEFAULT_IMGSZ, conf=args.conf)
    root = Path(__file__).resolve().parent.parent
    out_train = Path(args.output_train)
    if not out_train.is_absolute():
        out_train = root / out_train
    out_train.parent.mkdir(parents=True, exist_ok=True)

    seqs, labels = process_dir(embedder, Path(args.train_dir), args.stride, args.conf,
                               not args.no_central_zone, args.limit)
    np.savez(out_train, sequences=np.array(seqs, dtype=object), labels=np.array(labels))
    print("Сохранено:", out_train)
    if seqs:
        all_frames = np.concatenate([np.asarray(s, dtype=np.float32) for s in seqs], axis=0)
        mean = all_frames.mean(axis=0).astype(np.float32)
        std = all_frames.std(axis=0).astype(np.float32)
        std[std < 1e-6] = 1.0
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(MODELS_DIR / "feature_scaler.npz", mean=mean, std=std)
        print("Сохранён scaler:", MODELS_DIR / "feature_scaler.npz")

    if args.val_dir:
        seqs, labels = process_dir(embedder, Path(args.val_dir), args.stride, args.conf,
                                   not args.no_central_zone, args.limit)
        out_val = Path(args.output_val)
        if not out_val.is_absolute():
            out_val = root / out_val
        np.savez(out_val, sequences=np.array(seqs, dtype=object), labels=np.array(labels))
        print("Сохранено:", out_val)


if __name__ == "__main__":
    main()
