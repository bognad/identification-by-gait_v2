import math
from typing import Dict, Tuple

import numpy as np

from .config import FEATURE_DIM
from .keypoints import KP

_ANGLE_NAMES = [
    "L_elbow", "R_elbow",
    "L_knee", "R_knee",
    "L_hip", "R_hip",
    "L_shoulder", "R_shoulder",
    "L_ankle", "R_ankle",
    "L_foot", "R_foot",
]

_LENGTH_NAMES = [
    "torso", "left_leg", "right_leg", "left_foot", "right_foot", "shoulder_width",
]


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-8:
        return 0.0
    cosine = float(np.dot(ba, bc) / denom)
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def feature_from_keypoints(kps: np.ndarray, conf_thr: float = 0.30) -> Tuple[np.ndarray, Dict]:
    """41 -> 54 признаков для новой 18-точечной pose-модели.

    kps: (18, 3) в координатах исходного кадра: x, y, confidence.
    """
    kps = np.asarray(kps, dtype=np.float32)
    if kps.shape != (18, 3):
        raise ValueError(f"Ожидались keypoints (18, 3), получено {kps.shape}")

    def valid(i: int) -> bool:
        x, y, c = kps[i]
        return bool(c >= conf_thr and np.isfinite(x) and np.isfinite(y) and (x != 0 or y != 0))

    def point(i: int, fallback: np.ndarray) -> np.ndarray:
        if valid(i):
            return np.array([kps[i, 0], kps[i, 1]], dtype=np.float32)
        return fallback

    # Центр тела: таз, при недостоверности — COG/плечи/нос.
    hips = [i for i in (KP["left_hip"], KP["right_hip"]) if valid(i)]
    if hips:
        center = np.mean([kps[i, :2] for i in hips], axis=0).astype(np.float32)
    elif valid(KP["cog"]):
        center = kps[KP["cog"], :2].astype(np.float32)
    elif valid(KP["left_shoulder"]) and valid(KP["right_shoulder"]):
        center = (kps[KP["left_shoulder"], :2] + kps[KP["right_shoulder"], :2]) / 2.0
    elif valid(KP["nose"]):
        center = kps[KP["nose"], :2].astype(np.float32)
    else:
        center = np.zeros(2, dtype=np.float32)

    # Рост: нос -> центр стоп. Центр стоп по доступным точкам.
    foot_ids = [KP["left_ankle"], KP["right_ankle"], KP["left_heel"], KP["right_heel"],
                KP["left_big_toe"], KP["right_big_toe"]]
    foot_points = [kps[i, :2] for i in foot_ids if valid(i)]
    foot_center = np.mean(foot_points, axis=0).astype(np.float32) if foot_points else center
    nose = point(KP["nose"], center)
    height = _dist(nose, foot_center)
    if height < 1e-3:
        shoulder_mid = (point(KP["left_shoulder"], center) + point(KP["right_shoulder"], center)) / 2.0
        height = _dist(shoulder_mid, center) * 2.0
    if height < 1e-3:
        height = 1.0

    # 36 координат: все 18 точек относительно центра таза, нормированные на рост.
    coords = []
    for i in range(18):
        p = point(i, center)
        coords.extend([(p[0] - center[0]) / height, (p[1] - center[1]) / height])
    coords = np.asarray(coords, dtype=np.float32)

    l_sh = point(KP["left_shoulder"], center)
    r_sh = point(KP["right_shoulder"], center)
    l_el = point(KP["left_elbow"], center)
    r_el = point(KP["right_elbow"], center)
    l_wr = point(KP["left_wrist"], center)
    r_wr = point(KP["right_wrist"], center)
    l_hip = point(KP["left_hip"], center)
    r_hip = point(KP["right_hip"], center)
    l_kn = point(KP["left_knee"], center)
    r_kn = point(KP["right_knee"], center)
    l_an = point(KP["left_ankle"], center)
    r_an = point(KP["right_ankle"], center)
    l_toe = point(KP["left_big_toe"], l_an)
    r_toe = point(KP["right_big_toe"], r_an)
    l_heel = point(KP["left_heel"], l_an)
    r_heel = point(KP["right_heel"], r_an)

    angles = np.array([
        _angle(l_sh, l_el, l_wr),
        _angle(r_sh, r_el, r_wr),
        _angle(l_hip, l_kn, l_an),
        _angle(r_hip, r_kn, r_an),
        _angle(l_sh, l_hip, l_kn),
        _angle(r_sh, r_hip, r_kn),
        _angle(l_hip, l_sh, l_el),
        _angle(r_hip, r_sh, r_el),
        _angle(l_kn, l_an, l_toe),
        _angle(r_kn, r_an, r_toe),
        _angle(l_heel, l_an, l_toe),
        _angle(r_heel, r_an, r_toe),
    ], dtype=np.float32)

    shoulder_mid = (l_sh + r_sh) / 2.0
    hip_mid = (l_hip + r_hip) / 2.0
    lengths = np.array([
        _dist(shoulder_mid, hip_mid),
        _dist(l_hip, l_kn) + _dist(l_kn, l_an),
        _dist(r_hip, r_kn) + _dist(r_kn, r_an),
        _dist(l_heel, l_toe),
        _dist(r_heel, r_toe),
        _dist(l_sh, r_sh),
    ], dtype=np.float32) / height

    emb = np.concatenate([coords, angles, lengths]).astype(np.float32)
    emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)
    if emb.shape[0] != FEATURE_DIM:
        raise RuntimeError(f"Ожидалась размерность {FEATURE_DIM}, получено {emb.shape[0]}")

    debug = {
        "angles": dict(zip(_ANGLE_NAMES, angles.tolist())),
        "lengths": dict(zip(_LENGTH_NAMES, lengths.tolist())),
        "height": float(height),
        "center": tuple(float(v) for v in center),
    }
    return emb, debug
