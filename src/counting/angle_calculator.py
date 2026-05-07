"""
angle_calculator.py
Tính góc giữa các khớp từ keypoints.
"""

import numpy as np


def calculate_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Tính góc tại điểm b (trung tâm), giữa vector ba và bc.

    Args:
        a: Điểm đầu  (vd: hip)
        b: Điểm giữa (vd: knee) – góc được đo tại đây
        c: Điểm cuối (vd: ankle)

    Returns:
        Góc tính bằng độ (0–180)
    """
    a = np.array(a[:2], dtype=float)
    b = np.array(b[:2], dtype=float)
    c = np.array(c[:2], dtype=float)

    ba = a - b
    bc = c - b

    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    return float(angle)


def knee_angle(keypoints: np.ndarray, side: str = 'left') -> float:
    """
    Góc đầu gối: hip – knee – ankle.

    Args:
        keypoints: (17, 3) array
        side:      'left' hoặc 'right'

    Returns:
        Góc độ (float)
    """
    hip   = keypoints[11 if side == 'left' else 12]
    knee  = keypoints[13 if side == 'left' else 14]
    ankle = keypoints[15 if side == 'left' else 16]
    return calculate_angle(hip, knee, ankle)


def hip_angle(keypoints: np.ndarray, side: str = 'left') -> float:
    """
    Góc hông: shoulder – hip – knee.
    """
    shoulder = keypoints[5 if side == 'left' else 6]
    hip      = keypoints[11 if side == 'left' else 12]
    knee     = keypoints[13 if side == 'left' else 14]
    return calculate_angle(shoulder, hip, knee)


def torso_angle(keypoints: np.ndarray) -> float:
    """
    Góc nghiêng thân người: shoulder_mid – hip_mid theo trục dọc.
    Trả về góc so với đường thẳng đứng (0 = đứng thẳng).
    """
    l_sh = keypoints[5][:2]
    r_sh = keypoints[6][:2]
    l_hp = keypoints[11][:2]
    r_hp = keypoints[12][:2]

    sh_mid = (l_sh + r_sh) / 2
    hp_mid = (l_hp + r_hp) / 2

    vec = sh_mid - hp_mid
    vertical = np.array([0, -1], dtype=float)

    cos_a = np.dot(vec, vertical) / (np.linalg.norm(vec) * np.linalg.norm(vertical) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))


def average_knee_angle(keypoints: np.ndarray) -> float:
    """Trung bình góc hai đầu gối."""
    return (knee_angle(keypoints, 'left') + knee_angle(keypoints, 'right')) / 2.0
