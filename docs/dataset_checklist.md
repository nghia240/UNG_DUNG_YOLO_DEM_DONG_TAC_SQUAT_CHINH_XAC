# 📦 Dataset – Squat Pose Detection

## Tổng Quan

| Thuộc tính | Thông tin |
|---|---|
| **Tên** | Squat Pose Dataset v1.0 |
| **Kích thước mục tiêu** | ~2,000 frame ảnh |
| **Format label** | YOLO Pose (17 keypoints COCO) |
| **Tỷ lệ chia** | 80% train / 10% val / 10% test |

---

## ✅ Danh Sách Thu Thập (Checklist)

### Góc quay
- [x] Góc trực diện (camera phía trước)
- [x] Góc cạnh (camera bên trái / bên phải)
- [x] Góc chéo 45°
- [ ] Góc cao (camera trên cao)

### Điều kiện ánh sáng
- [x] Ánh sáng trong nhà (phòng gym bình thường)
- [x] Ánh sáng tốt, rõ ràng
- [ ] Ánh sáng yếu / tối
- [ ] Ngược sáng
- [ ] Ánh sáng huỳnh quang flicker

### Trang phục
- [x] Quần áo thể thao ôm (dễ nhận keypoint)
- [ ] Quần áo rộng / hoodie (thách thức)
- [ ] Quần áo màu tối trên nền tối

### Môi trường
- [x] Phòng gym có gương
- [x] Phòng tập tại nhà
- [ ] Ngoài trời (ánh sáng thay đổi)
- [ ] Nền phức tạp (nhiều người, đồ vật)

### Đặc điểm người tập
- [x] Nam giới
- [ ] Nữ giới
- [x] Người trưởng thành (20–40 tuổi)
- [ ] Người cao tuổi (>50 tuổi)
- [ ] Người tập có vóc dáng khác nhau (gầy, béo, cao, thấp)
- [ ] Người khuyết tật / dùng thiết bị hỗ trợ

### Kỹ thuật động tác
- [x] Squat đúng kỹ thuật chuẩn
- [x] Squat xuống nửa chừng (half squat)
- [ ] Squat lỗi (gối vào trong, lưng còng)
- [ ] Squat với tạ (barbell back squat)
- [ ] Goblet squat / Sumo squat

### Số người trong frame
- [x] 1 người
- [ ] 2–3 người cùng lúc (multi-person)
- [ ] Bị che khuất một phần (occlusion)

---

## 🗂️ Nguồn Dữ Liệu

| Nguồn | Số lượng ước tính | Trạng thái |
|---|---|---|
| Video tự thu thập | ~800 frame | ⬜ Chưa xong |
| COCO Pose Dataset | ~500 frame (lọc squat) | ⬜ Chưa lọc |
| Roboflow (squat pose) | ~400 frame | ⬜ Chưa tải |
| Kaggle datasets | ~300 frame | ⬜ Chưa tải |
| **Tổng** | **~2,000** | |

---

## 📋 Format Label YOLO Pose

Mỗi file `.txt` tương ứng với ảnh cùng tên:

```
<class_id> <cx> <cy> <w> <h> <kp1_x> <kp1_y> <kp1_v> ... <kp17_x> <kp17_y> <kp17_v>
```

- `class_id`: luôn là `0` (person)
- `cx, cy, w, h`: tọa độ bounding box (normalized 0–1)
- `kp_x, kp_y`: tọa độ keypoint (normalized 0–1)
- `kp_v`: visibility: `0`=không thấy, `1`=bị che, `2`=thấy rõ

### 17 Keypoints COCO

| Index | Tên | Quan trọng cho Squat |
|---|---|---|
| 0 | nose | |
| 1 | left_eye | |
| 2 | right_eye | |
| 3 | left_ear | |
| 4 | right_ear | |
| 5 | left_shoulder | |
| 6 | right_shoulder | |
| 7 | left_elbow | |
| 8 | right_elbow | |
| 9 | left_wrist | |
| 10 | right_wrist | |
| **11** | **left_hip** | ✅ Góc hông |
| **12** | **right_hip** | ✅ Góc hông |
| **13** | **left_knee** | ✅ Góc đầu gối |
| **14** | **right_knee** | ✅ Góc đầu gối |
| **15** | **left_ankle** | ✅ Điểm tựa |
| **16** | **right_ankle** | ✅ Điểm tựa |

---

## 🔧 Augmentation Áp Dụng

| Kỹ thuật | Tham số | Ghi chú |
|---|---|---|
| Horizontal flip | p=0.5 | Áp dụng cả keypoints |
| Brightness/Contrast | ±20% | Bổ sung ánh sáng yếu |
| Hue/Saturation | hsv_h=0.015, hsv_s=0.7 | |
| Rotation | ±10° | |
| Scale | 0.5–1.5× | |
| Mosaic | p=1.0 (training) | |
| Blur | p=0.1 | Giả lập camera kém |
| **Không** vertical flip | — | Squat có hướng trọng lực |

---

## ⚠️ Thiếu / Cần Bổ Sung

> **Ưu tiên cao:**
> 1. Ảnh Squat góc bên (side view) – quan trọng để tính góc đầu gối chính xác
> 2. Ảnh người mặc đồ rộng / màu tối
> 3. Điều kiện ánh sáng yếu
> 4. Squat lỗi kỹ thuật (để phân biệt đúng/sai về sau)
> 5. Ảnh multi-person (2–3 người cùng frame)

---

## 📥 Cách Tải Dataset Roboflow

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("squat-detection").project("squat-pose")
dataset = project.version(1).download("yolov8")  # tương thích YOLO11
```

## 📥 Cách Lọc COCO Pose

```python
# Lọc ảnh squat từ COCO (dùng category 'person' + annotation tự chọn)
# Xem notebook: notebooks/01_data_exploration.ipynb
```
