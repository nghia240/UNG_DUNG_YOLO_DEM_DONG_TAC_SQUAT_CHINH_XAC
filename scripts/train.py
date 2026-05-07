"""
scripts/train.py
Fine-tune YOLO11 Pose trên dataset Squat.

Usage:
    python scripts/train.py
    python scripts/train.py --epochs 100 --batch 16 --device cuda
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO11 Pose – Squat Dataset")
    parser.add_argument('--model',   default='yolo11n-pose.pt',     help='Base model')
    parser.add_argument('--data',    default='dataset/dataset.yaml', help='Dataset config')
    parser.add_argument('--epochs',  type=int,   default=100,        help='Số epochs')
    parser.add_argument('--batch',   type=int,   default=16,         help='Batch size')
    parser.add_argument('--imgsz',   type=int,   default=640,        help='Image size')
    parser.add_argument('--device',  default='',                     help='cuda / cpu / 0,1,...')
    parser.add_argument('--workers', type=int,   default=4,          help='Dataloader workers')
    parser.add_argument('--project', default='results',              help='Thư mục lưu kết quả')
    parser.add_argument('--name',    default='squat_v1',             help='Tên run')
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dataset config: {data_path}")

    print(f"[INFO] Load model: {args.model}")
    model = YOLO(args.model)

    print(f"[INFO] Bắt đầu training {args.epochs} epochs ...")
    results = model.train(
        data     = str(data_path),
        epochs   = args.epochs,
        batch    = args.batch,
        imgsz    = args.imgsz,
        device   = args.device,
        workers  = args.workers,
        project  = args.project,
        name     = args.name,
        save     = True,
        plots    = True,
        # Augmentation
        flipud   = 0.0,   # Không lật dọc (pose có hướng)
        fliplr   = 0.5,
        hsv_h    = 0.015,
        hsv_s    = 0.7,
        hsv_v    = 0.4,
        degrees  = 10,
        translate= 0.1,
        scale    = 0.5,
        mosaic   = 1.0,
    )

    # Copy best weight ra thư mục models/
    best_src = Path(results.save_dir) / 'weights' / 'best.pt'
    best_dst = Path('models/weights/best.pt')
    best_dst.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy(best_src, best_dst)
    print(f"[INFO] Đã lưu best weight → {best_dst}")
    print(f"[INFO] Training hoàn tất. Kết quả tại: {results.save_dir}")


if __name__ == '__main__':
    main()
