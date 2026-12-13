import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .config import (
    DEFAULT_CENTRAL_ZONE, DEFAULT_CONF, DEFAULT_IMGSZ, DEFAULT_STRIDE,
    FEATURE_DIM, EMBEDDING_DIM, CENTRAL_ZONE_RANGE, FEATURE_SCALER,
)
from .features import feature_from_keypoints
from .gait_model import load_gait_model


@dataclass
class GaitResult:
    video_path: str
    sequence: np.ndarray
    embedding: np.ndarray
    used_frames: int
    total_frames: int
    elapsed: float
    mode: str = "stats"
    debug: dict = field(default_factory=dict)


class GaitEmbedder:
    """Новый 18-точечный pipeline: YOLO -> 54D признаки -> LSTM -> 128D эмбеддинг."""

    def __init__(
        self,
        yolo_path: str | Path,
        lstm_path: str | Path,
        device: str = "cpu",
        imgsz: int = DEFAULT_IMGSZ,
        conf: float = DEFAULT_CONF,
    ):
        self.yolo_path = str(yolo_path)
        self.lstm_path = str(lstm_path)
        self.device = device
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self._yolo = None
        self._lstm = None
        self._scaler = None

    @property
    def loaded(self) -> bool:
        return self._yolo is not None and self._lstm is not None

    def load_yolo(self):
        if self._yolo is not None:
            return self._yolo
        if not Path(self.yolo_path).exists():
            raise FileNotFoundError(f"YOLO-модель не найдена: {self.yolo_path}")
        from ultralytics import YOLO
        self._yolo = YOLO(self.yolo_path)
        return self._yolo

    def load_lstm(self):
        if self._lstm is not None:
            return self._lstm
        if not Path(self.lstm_path).exists():
            raise FileNotFoundError(f"LSTM-модель не найдена: {self.lstm_path}")
        self._lstm = load_gait_model(self.lstm_path, self.device)
        return self._lstm

    def load(self):
        self.load_yolo()
        self.load_lstm()
        return self

    @property
    def yolo(self):
        return self.load_yolo()

    @property
    def lstm(self):
        return self.load_lstm()

    def embed_sequence(self, sequence: np.ndarray, mode: str = "stats") -> np.ndarray:
        seq = np.asarray(sequence, dtype=np.float32)
        if seq.ndim != 2 or seq.shape[1] != FEATURE_DIM:
            raise ValueError(f"Ожидалась последовательность (T, {FEATURE_DIM}), получено {seq.shape}")

        if mode == "lstm":
            import torch
            x = torch.from_numpy(seq).unsqueeze(0).to(self.device)
            with torch.no_grad():
                emb, _ = self.lstm(x)
            out = emb[0].detach().cpu().numpy().astype(np.float32)
        else:
            # Устойчивый временной дескриптор: среднее + стандартное отклонение.
            work = seq
            if self._scaler is None and Path(FEATURE_SCALER).exists():
                try:
                    z = np.load(FEATURE_SCALER)
                    mean = z["mean"].astype(np.float32)
                    std = z["std"].astype(np.float32)
                    std[std < 1e-6] = 1.0
                    self._scaler = (mean, std)
                except Exception:
                    self._scaler = None
            if self._scaler is not None:
                mean, std = self._scaler
                work = (seq - mean) / std
            out = np.concatenate([work.mean(axis=0), work.std(axis=0)]).astype(np.float32)
            if out.shape[0] < EMBEDDING_DIM:
                out = np.pad(out, (0, EMBEDDING_DIM - out.shape[0]))
            elif out.shape[0] > EMBEDDING_DIM:
                out = out[:EMBEDDING_DIM]
        out = out.astype(np.float32)
        n = float(np.linalg.norm(out))
        return out / n if n > 1e-12 else out

    def extract_sequence(
        self,
        video_path: str | Path,
        stride: int = DEFAULT_STRIDE,
        conf_thr: float = DEFAULT_CONF,
        central_zone: bool = DEFAULT_CENTRAL_ZONE,
        max_frames: Optional[int] = None,
        preview_cb: Optional[Callable] = None,
        progress_cb: Optional[Callable] = None,
        min_frames: int = 8,
    ) -> tuple[np.ndarray, int, int, dict]:
        import cv2

        self.load_yolo()
        video_path = str(video_path)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Не удалось открыть видео: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        stride = max(1, int(stride))
        features = []
        last_debug = {}
        frame_idx = 0
        started = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if max_frames is not None and frame_idx >= max_frames:
                    break

                if frame_idx % stride == 0:
                    results = self.yolo.predict(
                        frame, verbose=False, conf=max(0.05, self.conf * 0.5),
                        imgsz=self.imgsz, device=self.device,
                    )
                    r = results[0] if results else None
                    if r is None or r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
                        if progress_cb:
                            progress_cb(frame_idx, total)
                        frame_idx += 1
                        continue

                    boxes = r.boxes.xyxy.detach().cpu().numpy()
                    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                    person_idx = int(np.argmax(areas))
                    kps_all = r.keypoints.data.detach().cpu().numpy()
                    if person_idx >= len(kps_all):
                        if progress_cb:
                            progress_cb(frame_idx, total)
                        frame_idx += 1
                        continue
                    kps = kps_all[person_idx]

                    nose_x = float(kps[0, 0])
                    in_zone = True
                    if central_zone and width > 0:
                        x_norm = nose_x / width
                        in_zone = CENTRAL_ZONE_RANGE[0] <= x_norm <= CENTRAL_ZONE_RANGE[1]

                    if in_zone:
                        feature, debug = feature_from_keypoints(kps, conf_thr)
                        features.append(feature)
                        last_debug = debug
                        if preview_cb:
                            preview_cb(frame, kps, feature, frame_idx, len(features), debug)
                    elif preview_cb:
                        preview_cb(frame, kps, None, frame_idx, len(features), last_debug)

                if progress_cb:
                    progress_cb(frame_idx, total)
                frame_idx += 1
        finally:
            cap.release()

        if len(features) < min_frames:
            raise RuntimeError(
                f"Набрано слишком мало кадров: {len(features)} (нужно минимум {min_frames}). "
                "Попробуйте уменьшить stride, порог уверенности или отключить центральную зону."
            )

        sequence = np.stack(features, axis=0).astype(np.float32)
        elapsed = time.perf_counter() - started
        self._last_info = {"fps": fps, "width": width, "height": height}
        return sequence, len(features), max(total, frame_idx), last_debug

    def process_video(self, video_path: str | Path, mode: str = "stats", **kwargs) -> GaitResult:
        sequence, used, total, debug = self.extract_sequence(video_path, **kwargs)
        embedding = self.embed_sequence(sequence, mode=mode)
        return GaitResult(
            video_path=str(video_path),
            sequence=sequence,
            embedding=embedding,
            used_frames=used,
            total_frames=total,
            elapsed=0.0,
            mode=mode,
            debug=debug,
        )
