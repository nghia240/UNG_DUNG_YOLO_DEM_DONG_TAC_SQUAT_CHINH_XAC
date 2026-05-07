"""
pose_detector.py
Phát hiện pose người sử dụng YOLO11 Pose model.
"""

from ultralytics import YOLO
import numpy as np
import cv2


KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

KP = {name: idx for idx, name in enumerate(KEYPOINT_NAMES)}


class PoseDetector:
    """
    Wrapper YOLO11 Pose Detection.
    
    Attributes:
        model: YOLO model instance
        conf:  Ngưỡng confidence
        iou:   Ngưỡng IoU NMS
    """

    def __init__(self, model_path: str = "yolo11n-pose.pt", conf: float = 0.5, iou: float = 0.7):
        """
        Args:
            model_path: Đường dẫn file .pt (hoặc tên model để auto-download)
            conf:       Confidence threshold (0-1)
            iou:        IoU threshold for NMS (0-1)
        """
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Phát hiện pose trong một frame.

        Args:
            frame: BGR image (numpy array)

        Returns:
            List of person dicts:
            {
                'bbox':      [x1, y1, x2, y2],
                'conf':      float,
                'keypoints': np.ndarray shape (17, 3) – (x, y, visibility)
            }
        """
        results = self.model(frame, conf=self.conf, iou=self.iou, verbose=False)
        persons = []

        for result in results:
            if result.keypoints is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()          # (N, 4)
            confs = result.boxes.conf.cpu().numpy()          # (N,)
            kpts  = result.keypoints.data.cpu().numpy()      # (N, 17, 3)

            for i in range(len(boxes)):
                persons.append({
                    'bbox':      boxes[i].tolist(),
                    'conf':      float(confs[i]),
                    'keypoints': kpts[i],        # (17, 3): x, y, visibility
                })

        return persons

    def get_keypoint(self, keypoints: np.ndarray, name: str) -> tuple[float, float, float]:
        """
        Lấy tọa độ một keypoint theo tên.

        Args:
            keypoints: (17, 3) array
            name:      Tên keypoint (vd: 'left_knee')

        Returns:
            (x, y, visibility)
        """
        idx = KP[name]
        return tuple(keypoints[idx])

    def is_keypoint_visible(self, keypoints: np.ndarray, name: str, threshold: float = 0.5) -> bool:
        """Kiểm tra keypoint có đủ tin cậy không."""
        _, _, vis = self.get_keypoint(keypoints, name)
        return vis >= threshold
