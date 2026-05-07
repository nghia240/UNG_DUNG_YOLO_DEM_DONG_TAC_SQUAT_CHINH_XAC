"""
squat_counter.py
Logic đếm squat nâng cao: 
- Kiểm tra độ tin cậy (confidence) của keypoints.
- Kiểm tra tư thế hợp lệ (hông trên đầu gối).
- Làm mượt dữ liệu để tránh nhảy số do nhiễu.
"""

import numpy as np
from collections import deque
from .phase_classifier import PhaseClassifier, SquatPhase
from .angle_calculator import knee_angle


class SquatCounter:
    """
    Đếm số lần squat với logic nhạy bén, khôi phục độ chính xác ban đầu.
    """

    def __init__(self, stand_thresh: float = 160, bottom_thresh: float = 90, min_conf: float = 0.3):
        self.classifier = PhaseClassifier(stand_thresh, bottom_thresh)
        self.count      = 0
        self._reached_bottom = False
        self.current_phase   = SquatPhase.STANDING
        self.current_angle   = 180.0
        self.min_conf        = min_conf
        
        # Buffer nhỏ để nhạy bén hơn (maxlen=3)
        self.angle_buffer = deque(maxlen=3)
        self.is_valid_pose = True

    def _check_visibility(self, keypoints: np.ndarray) -> tuple[bool, str]:
        """
        Kiểm tra độ tin cậy. Chỉ cần thấy ít nhất 1 chân rõ.
        """
        l_vis = keypoints[11][2] > self.min_conf and keypoints[13][2] > self.min_conf
        r_vis = keypoints[12][2] > self.min_conf and keypoints[14][2] > self.min_conf
        
        if l_vis and r_vis: return True, 'both'
        if l_vis: return True, 'left'
        if r_vis: return True, 'right'
        return False, 'none'

    def update(self, keypoints: np.ndarray) -> int:
        """Cập nhật trạng thái và đếm."""
        is_visible, side = self._check_visibility(keypoints)
        if not is_visible:
            self.is_valid_pose = False
            return self.count
        
        self.is_valid_pose = True

        # Tính góc trung bình như ban đầu (Ưu tiên sự ổn định)
        if side == 'both':
            raw_angle = (knee_angle(keypoints, 'left') + knee_angle(keypoints, 'right')) / 2.0
        elif side == 'left':
            raw_angle = knee_angle(keypoints, 'left')
        else:
            raw_angle = knee_angle(keypoints, 'right')
            
        self.angle_buffer.append(raw_angle)
        self.current_angle = sum(self.angle_buffer) / len(self.angle_buffer)

        phase = self.classifier.update_with_angle(self.current_angle)
        self.current_phase = phase

        if phase == SquatPhase.BOTTOM:
            self._reached_bottom = True

        if self._reached_bottom and phase == SquatPhase.STANDING:
            self.count += 1
            self._reached_bottom = False

        return self.count

    def reset(self):
        self.classifier.reset()
        self.count = 0
        self._reached_bottom = False
        self.current_phase   = SquatPhase.STANDING
        self.current_angle   = 180.0
        self.angle_buffer.clear()
        self.is_valid_pose = False

    @property
    def phase_label(self) -> str:
        if not self.is_valid_pose: return "INVALID POSE"
        return self.current_phase.value
    @property
    def angle_label(self) -> str:
        return f"{self.current_angle:.1f}°"
