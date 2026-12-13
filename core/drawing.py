from typing import Optional

import cv2
import numpy as np

from .keypoints import KP, SKELETON_EDGES

COLORS = {
    "left": (70, 180, 255),
    "right": (255, 120, 160),
    "neutral": (200, 220, 240),
    "cog": (0, 210, 255),
}


def draw_pose(frame: np.ndarray, kps: np.ndarray, conf_thr: float = 0.30) -> np.ndarray:
    out = frame.copy()
    kps = np.asarray(kps)
    if kps.ndim != 2 or kps.shape[0] < 18:
        return out

    def pt(i):
        x, y, c = kps[i]
        return int(x), int(y), float(c)

    for a, b in SKELETON_EDGES:
        left_side = a in (KP["left_shoulder"], KP["left_elbow"], KP["left_wrist"],
                          KP["left_hip"], KP["left_knee"], KP["left_ankle"],
                          KP["left_heel"], KP["left_big_toe"])
        right_side = a in (KP["right_shoulder"], KP["right_elbow"], KP["right_wrist"],
                           KP["right_hip"], KP["right_knee"], KP["right_ankle"],
                           KP["right_heel"], KP["right_big_toe"])
        color = COLORS["left"] if left_side else (COLORS["right"] if right_side else COLORS["neutral"])
        xa, ya, ca = pt(a)
        xb, yb, cb = pt(b)
        if ca >= conf_thr and cb >= conf_thr:
            cv2.line(out, (xa, ya), (xb, yb), color, 2, cv2.LINE_AA)

    for i in range(17):
        x, y, c = pt(i)
        if c < conf_thr:
            continue
        if i in (KP["left_big_toe"], KP["left_heel"]):
            color = COLORS["left"]
        elif i in (KP["right_big_toe"], KP["right_heel"]):
            color = COLORS["right"]
        elif i in (KP["left_shoulder"], KP["left_elbow"], KP["left_wrist"],
                   KP["left_hip"], KP["left_knee"], KP["left_ankle"]):
            color = COLORS["left"]
        elif i in (KP["right_shoulder"], KP["right_elbow"], KP["right_wrist"],
                   KP["right_hip"], KP["right_knee"], KP["right_ankle"]):
            color = COLORS["right"]
        else:
            color = COLORS["neutral"]
        cv2.circle(out, (x, y), 4, color, -1, cv2.LINE_AA)

    x, y, c = pt(KP["cog"])
    if c >= conf_thr:
        cv2.drawMarker(out, (x, y), COLORS["cog"], cv2.MARKER_DIAMOND, 14, 2)
        cv2.putText(out, "COG", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    COLORS["cog"], 1, cv2.LINE_AA)
    return out
