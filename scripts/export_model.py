"""
scripts/export_model.py
Xuất mô hình YOLO11 sang các định dạng khác (ONNX, TensorRT, TFLite).
"""

import argparse
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="Export YOLO11 Model")
    parser.add_argument('--model', default='models/weights/best.pt', help='Path to PyTorch model')
    parser.add_argument('--format', default='onnx', help='Format: onnx, engine, tflite, coreml, etc.')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    return parser.parse_args()

def main():
    args = parse_args()
    
    print(f"[INFO] Loading model: {args.model}")
    model = YOLO(args.model)
    
    print(f"[INFO] Exporting to {args.format} format...")
    path = model.export(format=args.format, imgsz=args.imgsz)
    
    print(f"[SUCCESS] Model exported to: {path}")

if __name__ == '__main__':
    main()
