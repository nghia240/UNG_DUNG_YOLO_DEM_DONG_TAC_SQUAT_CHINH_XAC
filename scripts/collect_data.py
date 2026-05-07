"""
scripts/collect_data.py
Trích xuất frame từ video và lưu vào data/processed/.

Usage:
    python scripts/collect_data.py --video data/raw/squat1.mp4 --interval 5
    python scripts/collect_data.py --video data/raw/ --interval 10   # Batch folder
"""

import argparse
import cv2
from pathlib import Path


def extract_frames(video_path: Path, out_dir: Path, interval: int = 5):
    """
    Trích xuất frame mỗi `interval` frame từ video.

    Args:
        video_path: Đường dẫn file video
        out_dir:    Thư mục lưu frame
        interval:   Lấy 1 frame mỗi N frame
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    saved = 0
    frame_idx = 0
    stem = video_path.stem

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval == 0:
            fname = out_dir / f"{stem}_{frame_idx:06d}.jpg"
            cv2.imwrite(str(fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
        frame_idx += 1

    cap.release()
    print(f"  [{video_path.name}] {total} frames → {saved} ảnh lưu tại {out_dir}")
    return saved


def main():
    parser = argparse.ArgumentParser(description="Trích xuất frame từ video Squat")
    parser.add_argument('--video',    required=True, help='File video hoặc thư mục chứa video')
    parser.add_argument('--out',      default='data/processed', help='Thư mục lưu frame')
    parser.add_argument('--interval', type=int, default=5, help='Lấy 1 frame mỗi N frame')
    args = parser.parse_args()

    video_path = Path(args.video)
    out_dir    = Path(args.out)

    if video_path.is_dir():
        videos = list(video_path.glob('*.mp4')) + list(video_path.glob('*.avi')) \
               + list(video_path.glob('*.mov'))
        print(f"[INFO] Tìm thấy {len(videos)} video trong {video_path}")
        total = sum(extract_frames(v, out_dir, args.interval) for v in videos)
    else:
        total = extract_frames(video_path, out_dir, args.interval)

    print(f"\n[DONE] Tổng số frame đã trích xuất: {total}")


if __name__ == '__main__':
    main()
