"""
phase_classifier.py
Phân loại pha động tác Squat: STANDING / DESCENDING / BOTTOM / ASCENDING
"""

from enum import Enum
from .angle_calculator import average_knee_angle


class SquatPhase(Enum):
    STANDING   = "STANDING"    # Đứng thẳng
    DESCENDING = "DESCENDING"  # Đang xuống
    BOTTOM     = "BOTTOM"      # Điểm dưới cùng
    ASCENDING  = "ASCENDING"   # Đang lên


# Ngưỡng góc đầu gối (độ)
THRESHOLD_STAND  = 160   # >= 160° → đứng thẳng
THRESHOLD_BOTTOM =  90   # <= 90°  → xuống đủ sâu (squat hợp lệ)


class PhaseClassifier:
    """
    Phân loại pha squat dựa trên góc đầu gối.
    Dùng state machine để tránh chuyển pha lộn xộn.
    """

    def __init__(self, stand_thresh: float = THRESHOLD_STAND, bottom_thresh: float = THRESHOLD_BOTTOM):
        self.stand_thresh  = stand_thresh
        self.bottom_thresh = bottom_thresh
        self.phase = SquatPhase.STANDING
        self._prev_angle: float | None = None

    def update(self, keypoints) -> SquatPhase:
        """
        Cập nhật pha dựa trên keypoints mới.
        """
        angle = average_knee_angle(keypoints)
        return self.update_with_angle(angle)

    def update_with_angle(self, angle: float) -> SquatPhase:
        """
        Cập nhật pha dựa trên góc đã tính (có thể đã được làm mượt).
        """
        if self._prev_angle is None:
            self._prev_angle = angle
            return self.phase

        going_down = angle < self._prev_angle
        going_up   = angle > self._prev_angle

        # Logic chuyển pha chính xác
        if angle >= self.stand_thresh:
            self.phase = SquatPhase.STANDING
        elif angle <= self.bottom_thresh:
            self.phase = SquatPhase.BOTTOM
        elif going_down and angle < self.stand_thresh:
            self.phase = SquatPhase.DESCENDING
        elif going_up and angle > self.bottom_thresh:
            self.phase = SquatPhase.ASCENDING

        self._prev_angle = angle
        return self.phase

    def reset(self):
        """Reset trạng thái (dùng khi đổi người hoặc bắt đầu set mới)."""
        self.phase = SquatPhase.STANDING
        self._prev_angle = None
