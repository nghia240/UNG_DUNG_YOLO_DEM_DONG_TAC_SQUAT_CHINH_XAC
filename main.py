"""
main.py – Entry point
Ứng dụng phát hiện và đếm động tác Squat Real-time bằng YOLO11.

Usage:
    python main.py --source 0                        # Webcam
    python main.py --source video.mp4               # File video
    python main.py --source 0 --model best.pt       # Custom model
    python main.py --source 0 --no-display          # Headless (chỉ log)
"""

import argparse
import cv2
import sys
from pathlib import Path

# Thêm src vào path
sys.path.insert(0, str(Path(__file__).parent))

from src.detection.pose_detector import PoseDetector
from src.counting.squat_counter import SquatCounter
from src.utils.visualizer import draw_skeleton, draw_hud, draw_bbox


def parse_args():
    parser = argparse.ArgumentParser(description="Squat Counter – YOLO11 Pose")
    parser.add_argument('--source',     default='0',                      help='Video source: 0=webcam, path=file')
    parser.add_argument('--model',      default='yolo11n-pose.pt',        help='Path to YOLO11 pose model')
    parser.add_argument('--conf',       type=float, default=0.5,          help='Confidence threshold')
    parser.add_argument('--iou',        type=float, default=0.7,          help='IoU threshold')
    parser.add_argument('--show-angles', action='store_true',             help='Hiển thị góc khớp')
    parser.add_argument('--no-display', action='store_true',              help='Không hiển thị cửa sổ')
    parser.add_argument('--save',       default='',                       help='Lưu output video (vd: out.mp4)')
    return parser.parse_args()


def main():
    args = parse_args()

    # Nguồn video
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Không mở được nguồn: {args.source}")
        sys.exit(1)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30

    # Writer (tùy chọn)
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.save, fourcc, fps_src, (w, h))

    # Khởi tạo detector và counters
    detector = PoseDetector(model_path=args.model, conf=args.conf, iou=args.iou)
    counters: dict[int, SquatCounter] = {}   # {person_idx: SquatCounter}

    print("[INFO] Bắt đầu nhận dạng. Nhấn 'q' để thoát, 'r' để reset đếm.")

    import time
    fps_display = 0
    t_prev = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Phát hiện pose
        persons = detector.detect(frame)

        # Cập nhật counter từng người
        for i, person in enumerate(persons):
            if i not in counters:
                counters[i] = SquatCounter()

            counters[i].update(person['keypoints'])

            # Vẽ
            draw_skeleton(frame, person['keypoints'])
            draw_bbox(frame, person['bbox'], label=f"#{i+1}")
            
            # Nếu pose không hợp lệ, vẽ cảnh báo
            if not counters[i].is_valid_pose:
                cv2.putText(frame, "INVALID POSE", (person['bbox'][0], person['bbox'][1]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            draw_hud(frame, counters[i], person_id=i)

        # FPS
        t_now = time.time()
        fps_display = 0.9 * fps_display + 0.1 * (1.0 / (t_now - t_prev + 1e-6))
        t_prev = t_now
        cv2.putText(frame, f"FPS: {fps_display:.1f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if writer:
            writer.write(frame)

        if not args.no_display:
            cv2.imshow("Squat Counter – YOLO11", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                for c in counters.values():
                    c.reset()
                print("[INFO] Reset bộ đếm.")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Tổng kết
    print("\n=== KẾT QUẢ ===")
    for i, c in counters.items():
        print(f"  Người #{i+1}: {c.count} lần squat")


if __name__ == '__main__':
    main()
