"""
scripts/annotate.py
Hỗ trợ trích xuất frame từ video để gán nhãn (Annotation).
"""

import cv2
import argparse
import os
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Extract frames for annotation")
    parser.add_argument('--source', required=True, help='Path to video file')
    parser.add_argument('--output', default='data/raw', help='Output directory')
    parser.add_argument('--interval', type=int, default=30, help='Frame interval')
    return parser.parse_args()

def main():
    args = parse_args()
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {args.source}")
        return

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    video_name = Path(args.source).stem
    count = 0
    saved = 0
    
    print(f"[INFO] Extracting frames from {args.source}...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if count % args.interval == 0:
            frame_path = output_dir / f"{video_name}_frame_{count:06d}.jpg"
            cv2.imwrite(str(frame_path), frame)
            saved += 1
            
        count += 1
        
    cap.release()
    print(f"[SUCCESS] Saved {saved} frames to {output_dir}")
    print("[INFO] You can now use tools like LabelImg or Roboflow to annotate these frames.")

if __name__ == '__main__':
    main()
