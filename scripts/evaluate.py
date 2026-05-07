"""
scripts/evaluate.py
Đánh giá mô hình trên tập test.

Usage:
    python scripts/evaluate.py --model models/weights/best.pt
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Đánh giá YOLO11 Pose – Squat")
    parser.add_argument('--model', default='models/weights/best.pt')
    parser.add_argument('--data',  default='dataset/dataset.yaml')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--device', default='')
    args = parser.parse_args()

    model = YOLO(args.model)
    metrics = model.val(
        data   = args.data,
        imgsz  = args.imgsz,
        batch  = args.batch,
        device = args.device,
        plots  = True,
        save_json = True,
    )

    print("\n=== KẾT QUẢ ĐÁNH GIÁ ===")
    print(f"  mAP50-95 (box) : {metrics.box.map:.4f}")
    print(f"  mAP50    (box) : {metrics.box.map50:.4f}")
    if hasattr(metrics, 'pose'):
        print(f"  mAP50-95 (pose): {metrics.pose.map:.4f}")
        print(f"  mAP50    (pose): {metrics.pose.map50:.4f}")


if __name__ == '__main__':
    main()
