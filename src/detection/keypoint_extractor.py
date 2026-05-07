"""
keypoint_extractor.py
Trích xuất và xử lý tọa độ 17 keypoints từ kết quả YOLO.
"""

import numpy as np

KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

KP = {name: idx for idx, name in enumerate(KEYPOINT_NAMES)}

def get_keypoint(keypoints: np.ndarray, name: str) -> tuple[float, float, float]:
    """Lấy tọa độ (x, y, visibility) của một keypoint."""
    if name not in KP:
        raise ValueError(f"Keypoint '{name}' không hợp lệ.")
    idx = KP[name]
    return tuple(keypoints[idx])

def get_multiple_keypoints(keypoints: np.ndarray, names: list[str]) -> dict[str, tuple]:
    """Lấy nhiều keypoints cùng lúc."""
    return {name: get_keypoint(keypoints, name) for name in names}

def is_visible(keypoints: np.ndarray, name: str, threshold: float = 0.5) -> bool:
    """Kiểm tra keypoint có xuất hiện rõ trong frame không."""
    _, _, vis = get_keypoint(keypoints, name)
    return vis >= threshold

def get_midpoint(k1: tuple, k2: tuple) -> tuple:
    """Tính trung điểm của 2 keypoints."""
    return ((k1[0] + k2[0]) / 2, (k1[1] + k2[1]) / 2)
