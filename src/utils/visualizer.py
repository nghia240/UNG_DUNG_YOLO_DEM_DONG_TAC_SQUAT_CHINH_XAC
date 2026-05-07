"""
visualizer.py
Vẽ keypoints, skeleton, HUD đếm squat lên frame.
"""

import cv2
import numpy as np
from ..counting.squat_counter import SquatCounter

# Màu cho từng phần cơ thể
COLORS = {
    'skeleton':   (0, 255, 0),
    'keypoint':   (0, 128, 255),
    'bbox':       (255, 255, 0),
    'text_bg':    (0, 0, 0),
    'text':       (255, 255, 255),
    'count':      (0, 255, 128),
    'phase':      (255, 200, 0),
    'angle':      (200, 200, 255),
    'warning':    (0, 0, 255),
}

# Kết nối skeleton COCO 17 điểm
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # Đầu
    (5, 6),                                    # Vai
    (5, 7), (7, 9),                            # Tay trái
    (6, 8), (8, 10),                           # Tay phải
    (5, 11), (6, 12), (11, 12),               # Thân
    (11, 13), (13, 15),                        # Chân trái
    (12, 14), (14, 16),                        # Chân phải
]

# Keypoints quan trọng cho squat (hiển thị to hơn)
SQUAT_KP = {11, 12, 13, 14, 15, 16}


def draw_skeleton(frame: np.ndarray, keypoints: np.ndarray, vis_thresh: float = 0.5):
    """Vẽ skeleton lên frame."""
    h, w = frame.shape[:2]

    # Vẽ đường nối
    for i, j in SKELETON:
        xi, yi, vi = keypoints[i]
        xj, yj, vj = keypoints[j]
        if vi >= vis_thresh and vj >= vis_thresh:
            pt1 = (int(xi * w) if xi <= 1 else int(xi),
                   int(yi * h) if yi <= 1 else int(yi))
            pt2 = (int(xj * w) if xj <= 1 else int(xj),
                   int(yj * h) if yj <= 1 else int(yj))
            cv2.line(frame, pt1, pt2, COLORS['skeleton'], 2, cv2.LINE_AA)

    # Vẽ điểm keypoint
    for idx, (x, y, v) in enumerate(keypoints):
        if v >= vis_thresh:
            px = int(x * w) if x <= 1 else int(x)
            py = int(y * h) if y <= 1 else int(y)
            radius = 6 if idx in SQUAT_KP else 4
            color  = COLORS['warning'] if idx in SQUAT_KP else COLORS['keypoint']
            cv2.circle(frame, (px, py), radius, color, -1, cv2.LINE_AA)

    # Vẽ góc gối trực tiếp lên khớp gối
    from ..counting.angle_calculator import knee_angle
    for side in ['left', 'right']:
        hip_idx = 11 if side == 'left' else 12
        knee_idx = 13 if side == 'left' else 14
        ankle_idx = 15 if side == 'left' else 16
        
        # Nếu thấy đủ 3 điểm của chân đó
        if all(keypoints[i][2] >= vis_thresh for i in [hip_idx, knee_idx, ankle_idx]):
            ang = knee_angle(keypoints, side)
            kx = int(keypoints[knee_idx][0] * w) if keypoints[knee_idx][0] <= 1 else int(keypoints[knee_idx][0])
            ky = int(keypoints[knee_idx][1] * h) if keypoints[knee_idx][1] <= 1 else int(keypoints[knee_idx][1])
            cv2.putText(frame, f"{int(ang)}", (kx + 10, ky), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, counter: SquatCounter, person_id: int = 0):
    """
    Vẽ HUD thông tin đếm squat góc trái màn hình.

    Args:
        frame:     Frame ảnh
        counter:   SquatCounter instance
        person_id: Index người (multi-person)
    """
    x, y = 20, 40 + person_id * 130
    lines = [
        (f"Person #{person_id + 1}", COLORS['text']),
        (f"Count : {counter.count}", COLORS['count']),
        (f"Phase : {counter.phase_label}", COLORS['phase']),
        (f"Angle : {counter.angle_label}", COLORS['angle']),
    ]

    for i, (text, color) in enumerate(lines):
        ty = y + i * 28
        # Nền chữ
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (x - 4, ty - th - 4), (x + tw + 4, ty + 4),
                      COLORS['text_bg'], -1)
        cv2.putText(frame, text, (x, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, color, 2, cv2.LINE_AA)


def draw_bbox(frame: np.ndarray, bbox: list, label: str = ""):
    """Vẽ bounding box."""
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS['bbox'], 2)
    if label:
        cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, COLORS['bbox'], 2, cv2.LINE_AA)
