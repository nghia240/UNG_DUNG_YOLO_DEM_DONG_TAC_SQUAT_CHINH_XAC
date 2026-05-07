# 🏋️ Ứng Dụng YOLO Phát Hiện và Đếm Động Tác Squat Chính Xác

> **Đại học Dainam – FIT-DNU**  
> Sinh viên: Nguyễn Văn Nghĩa  
> Giảng viên hướng dẫn: ThS Lê Trung Hiếu

---

## 📌 Tổng Quan

Hệ thống tự động phát hiện và đếm động tác Squat theo thời gian thực (Real-time) sử dụng mô hình **YOLO11 Pose Estimation**. Hệ thống phát hiện 17 keypoint khung xương người để phân loại pha Squat và đếm số lần chính xác.

---

## 🗂️ Cấu Trúc Thư Mục

```
squat_counter/
├── data/                          # Dữ liệu thô và xử lý
│   ├── raw/                       # Video gốc thu thập
│   ├── processed/                 # Frame đã trích xuất
│   └── augmented/                 # Dữ liệu sau augmentation
│
├── dataset/                       # Dataset chuẩn YOLO format
│   ├── images/
│   │   ├── train/                 # 80% – ~1,600 ảnh
│   │   ├── val/                   # 10% – ~200 ảnh
│   │   └── test/                  # 10% – ~200 ảnh
│   ├── labels/
│   │   ├── train/                 # Label keypoint YOLO format
│   │   ├── val/
│   │   └── test/
│   └── dataset.yaml               # Cấu hình dataset
│
├── models/
│   ├── weights/                   # Trọng số mô hình (.pt)
│   │   ├── yolo11n-pose.pt        # Pretrained
│   │   └── best.pt                # Fine-tuned (sau training)
│   └── configs/
│       └── yolo11_squat.yaml      # Cấu hình training
│
├── src/
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── pose_detector.py       # YOLO11 pose detection
│   │   └── keypoint_extractor.py  # Trích xuất 17 keypoints
│   ├── counting/
│   │   ├── __init__.py
│   │   ├── squat_counter.py       # Logic đếm squat
│   │   ├── phase_classifier.py    # Phân loại pha UP/DOWN
│   │   └── angle_calculator.py    # Tính góc khớp
│   └── utils/
│       ├── __init__.py
│       ├── visualizer.py          # Vẽ keypoints và UI
│       ├── video_utils.py         # Xử lý video/webcam
│       └── logger.py              # Ghi log kết quả
│
├── scripts/
│   ├── collect_data.py            # Thu thập frame từ video
│   ├── annotate.py                # Hỗ trợ annotation
│   ├── train.py                   # Script training
│   ├── evaluate.py                # Đánh giá mô hình
│   └── export_model.py            # Xuất ONNX/TFLite
│
├── notebooks/
│   ├── 01_data_exploration.ipynb  # Khám phá dataset
│   ├── 02_training.ipynb          # Training trên Colab
│   └── 03_evaluation.ipynb        # Phân tích kết quả
│
├── results/
│   ├── videos/                    # Video demo kết quả
│   └── logs/                      # Log training, metrics
│
├── docs/
│   └── keypoints_map.md           # Mô tả 17 keypoints COCO
│
├── requirements.txt
├── main.py                        # Entry point chạy real-time
└── README.md
```

---

## ⚙️ Cài Đặt

```bash
# Clone project
git clone <repo-url>
cd squat_counter

# Tạo môi trường ảo
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Cài thư viện
pip install -r requirements.txt
```

---

## 🚀 Chạy Ứng Dụng

```bash
# Real-time từ webcam
python main.py --source 0

# Từ file video
python main.py --source data/raw/squat_demo.mp4

# Xem kết quả với visualizer
python main.py --source 0 --show-angles --show-count
```

---

## 🏗️ Kiến Trúc YOLO11 Pose

| Thành phần | Mô tả |
|---|---|
| **Backbone** (CSP + C3k2) | Trích xuất đặc trưng đa tỉ lệ |
| **Neck** (PAN-FPN) | Kết hợp đặc trưng nhiều tầng |
| **Pose Head** | Dự đoán 17 keypoints + heatmap |

**Ưu điểm YOLO11:**
- ✅ Nhanh hơn YOLOv8 ~22% FPS
- ✅ Chính xác hơn YOLOv10 trên COCO Pose benchmark

---

## 📊 Dataset

| Tập | Số lượng | Tỷ lệ |
|---|---|---|
| Train | ~1,600 frame | 80% |
| Val | ~200 frame | 10% |
| Test | ~200 frame | 10% |

**Nguồn dữ liệu:**
- Video tự thu thập (nhiều góc: trước, bên, chéo 45°)
- COCO Pose Dataset
- Roboflow (squat pose)
- Kaggle

---

## 📈 Kết Quả (dự kiến)

| Metric | Giá trị |
|---|---|
| mAP@0.5 (pose) | > 85% |
| FPS (RTX 3060) | > 30 FPS |
| Độ chính xác đếm | > 95% |

---

## 🔮 Hướng Phát Triển

- [ ] Mở rộng sang Push-up, Plank, Deadlift, Lunge
- [ ] Phát hiện kỹ thuật lỗi và phản hồi tư thế Real-time
- [ ] Triển khai Mobile App (ONNX / TFLite)
- [ ] Kết nối ứng dụng Fitness theo dõi tiến độ cá nhân
