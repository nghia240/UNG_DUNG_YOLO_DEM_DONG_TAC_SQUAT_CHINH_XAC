"""
squat_telegram.py – Đếm Squat Full Screen + Telegram Bot (Phiên bản tích hợp)
===============================================================================
Tích hợp logic đếm chính xác từ app.py (state machine 4 pha + angle buffer)
với giao diện Full Screen + tự động gửi ảnh Telegram mỗi 10 lần squat.

Usage:
    python squat_telegram.py                    # Webcam mặc định
    python squat_telegram.py --source video.mp4 # File video

Phím tắt: q=Thoát, r=Reset, f=Toggle Fullscreen
"""

import cv2
import numpy as np
import math
import os
import time
import requests
import argparse
import threading
from collections import deque
from enum import Enum
from ultralytics import YOLO

# ============================================================
# 🔐 CẤU HÌNH TELEGRAM
# ============================================================
TELEGRAM_TOKEN = "8395435388:AAEGNd03d5j1c7JYq1W6KSoOeJdCszl77Vc"
CHAT_ID = "6465481692"
# ============================================================

# --- Cấu hình ---
MODEL_PATH = "yolo11n-pose.pt"
CONFIDENCE = 0.5
STAND_THRESH = 160     # Góc >= 160° → đứng thẳng (STANDING)
BOTTOM_THRESH = 110    # Góc <= 110° → ngồi sâu (BOTTOM)
MIN_CONF = 0.4         # Ngưỡng confidence keypoint (nới lỏng để dễ nhận diện)
SEND_EVERY = 1         # Gửi Telegram sau mỗi 1 lần squat
SAVE_DIR = "telegram_captures"
SNAP_FILE = "current_squat.jpg"  # File ghi đè mỗi lần (tiết kiệm dung lượng)
WINDOW_NAME = "He Thong Dem Squat AI - Nguyen Van Nghia"
CAM_WIDTH = 1280
CAM_HEIGHT = 720

# --- Màu sắc ---
COL_SKEL = (0, 255, 128)
COL_JOINT = (0, 200, 255)
COL_BBOX = (255, 180, 0)
COL_BG = (20, 20, 20)
COL_DOWN = (0, 0, 255)
COL_UP = (0, 255, 0)
COL_ARC = (255, 255, 0)
COL_CYAN = (255, 255, 0)
COL_WHITE = (255, 255, 255)
COL_GOLD = (0, 215, 255)
COL_ORANGE = (0, 165, 255)

# Skeleton (COCO 17 keypoints)
SKEL = [
    (0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),
]
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16
KEY_JOINTS = {L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE}


# ============================================================
# PHASE CLASSIFIER (Đơn giản 2 pha)
# ============================================================
class SquatPhase(Enum):
    UP   = "LEN"
    DOWN = "XUONG"


class PhaseClassifier:
    """Phân loại pha squat đơn giản 2 pha để nhạy hơn."""

    def __init__(self, stand_thresh=STAND_THRESH, bottom_thresh=BOTTOM_THRESH):
        self.stand_thresh = stand_thresh
        self.bottom_thresh = bottom_thresh
        self.phase = SquatPhase.UP

    def update(self, angle):
        if angle <= self.bottom_thresh:
            self.phase = SquatPhase.DOWN
        elif angle >= self.stand_thresh:
            self.phase = SquatPhase.UP
        return self.phase

    def reset(self):
        self.phase = SquatPhase.UP


# ============================================================
# SQUAT COUNTER (Nới lỏng + Smoothing keypoints)
# ============================================================
class SquatCounter:
    """
    Đếm squat với logic nới lỏng:
    - Chỉ cần thấy hông + gối 1 chân (mắt cá tùy chọn)
    - Smoothing keypoints qua 3 frame để giảm nhiễu
    - Đếm ngay khi từ trạng thái XUỐNG chuyển sang LÊN
    """

    def __init__(self, stand_thresh=STAND_THRESH, bottom_thresh=BOTTOM_THRESH):
        self.classifier = PhaseClassifier(stand_thresh, bottom_thresh)
        self.count = 0
        self.current_phase = SquatPhase.UP
        self.current_angle = 180.0
        self.angle_buffer = deque(maxlen=3)  # Buffer 3 frame để smoothing
        self.kp_buffers = {i: deque(maxlen=3) for i in range(17)}  # Smoothing keypoints
        self.is_valid_pose = True
        self.person_detected = False  # Phân biệt: không thấy người vs tư thế sai

    def _smooth_keypoints(self, keypoints):
        """Làm mượt tọa độ keypoints bằng trung bình 5 frame."""
        smoothed = keypoints.copy()
        for i in range(17):
            if keypoints[i][2] > MIN_CONF:
                self.kp_buffers[i].append(keypoints[i][:2].copy())
            if len(self.kp_buffers[i]) > 0:
                avg = np.mean(self.kp_buffers[i], axis=0)
                smoothed[i][0] = avg[0]
                smoothed[i][1] = avg[1]
        return smoothed

    def _check_visibility(self, keypoints):
        """Kiểm tra chân nào thấy rõ - CHỈ CẦN HÔNG + GỐI là đủ."""
        CONF_HK = 0.4   # Ngưỡng thấp cho hông và gối
        CONF_A = 0.4    # Ngưỡng rất thấp cho mắt cá (tùy chọn)

        # Chân trái: hông + gối bắt buộc, mắt cá tùy chọn
        l_hk = keypoints[L_HIP][2] > CONF_HK and keypoints[L_KNEE][2] > CONF_HK
        l_ankle = keypoints[L_ANKLE][2] > CONF_A
        l_vis = l_hk  # Chỉ cần hông + gối

        # Chân phải
        r_hk = keypoints[R_HIP][2] > CONF_HK and keypoints[R_KNEE][2] > CONF_HK
        r_ankle = keypoints[R_ANKLE][2] > CONF_A
        r_vis = r_hk

        if l_vis and r_vis: return True, 'both', l_ankle, r_ankle
        if l_vis: return True, 'left', l_ankle, False
        if r_vis: return True, 'right', False, r_ankle
        return False, 'none', False, False

    def _calc_knee_angle(self, keypoints, side, has_ankle):
        """Tính góc khớp gối. Nếu không có mắt cá, ước lượng từ hông + gối."""
        if side == 'left':
            hip, knee, ankle = keypoints[L_HIP], keypoints[L_KNEE], keypoints[L_ANKLE]
        else:
            hip, knee, ankle = keypoints[R_HIP], keypoints[R_KNEE], keypoints[R_ANKLE]

        a = np.array(hip[:2], dtype=float)
        b = np.array(knee[:2], dtype=float)

        if has_ankle and ankle[2] > MIN_CONF:
            c = np.array(ankle[:2], dtype=float)
        else:
            # Ước lượng: mắt cá nằm thẳng dưới gối
            c = np.array([b[0], b[1] + abs(a[1] - b[1])], dtype=float)

        ba = a - b
        bc = c - b
        norm = np.linalg.norm(ba) * np.linalg.norm(bc)
        if norm < 1e-6:
            return 180.0
        cos_ang = np.dot(ba, bc) / (norm + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0))))

    def update(self, keypoints):
        """Cập nhật trạng thái và đếm."""
        self.person_detected = True

        # Smoothing keypoints
        smoothed = self._smooth_keypoints(keypoints)

        is_visible, side, l_ankle, r_ankle = self._check_visibility(smoothed)
        if not is_visible:
            self.is_valid_pose = False
            return self.count

        self.is_valid_pose = True

        # Tính góc
        if side == 'both':
            ang_l = self._calc_knee_angle(smoothed, 'left', l_ankle)
            ang_r = self._calc_knee_angle(smoothed, 'right', r_ankle)
            raw_angle = (ang_l + ang_r) / 2.0
        elif side == 'left':
            raw_angle = self._calc_knee_angle(smoothed, 'left', l_ankle)
        else:
            raw_angle = self._calc_knee_angle(smoothed, 'right', r_ankle)

        # Smoothing góc
        self.angle_buffer.append(raw_angle)
        self.current_angle = sum(self.angle_buffer) / len(self.angle_buffer)

        # Cập nhật pha
        phase = self.classifier.update(self.current_angle)
        
        # Đếm: DOWN → UP = +1
        if self.current_phase == SquatPhase.DOWN and phase == SquatPhase.UP:
            self.count += 1

        self.current_phase = phase

        return self.count

    def reset(self):
        self.classifier.reset()
        self.count = 0
        self.current_phase = SquatPhase.UP
        self.current_angle = 180.0
        self.angle_buffer.clear()
        for buf in self.kp_buffers.values():
            buf.clear()
        self.is_valid_pose = True
        self.person_detected = False

    @property
    def phase_label(self):
        if not self.person_detected:
            return "DANG TIM NGUOI"
        if not self.is_valid_pose:
            return "TU THE CHUA RO"
        return self.current_phase.value


# ============================================================
# TELEGRAM
# ============================================================
def send_photo(image_path, caption):
    """Gửi ảnh qua Telegram Bot API."""
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    try:
        with open(image_path, "rb") as f:
            r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                              files={"photo": f}, timeout=15)
        ok = r.status_code == 200
        print(f"[TG] {'✅ Đã gửi' if ok else '❌ Lỗi'}: {r.status_code}")
        return ok
    except Exception as e:
        print(f"[TG] ❌ {e}")
        return False


def send_photo_bg(image_path, caption):
    """Gửi ảnh ở chế độ nền (background thread) để không làm đứng webcam."""
    # Đọc ảnh vào bộ nhớ trước để tránh race condition với file
    try:
        img_bytes = open(image_path, "rb").read()
    except Exception:
        return
    def _send():
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
        try:
            r = requests.post(url,
                              data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                              files={"photo": ("squat.jpg", img_bytes, "image/jpeg")},
                              timeout=15)
            ok = r.status_code == 200
            print(f"[TG] {'✅ Đã gửi' if ok else '❌ Lỗi'}: {r.status_code}")
        except Exception as e:
            print(f"[TG] ❌ {e}")
    t = threading.Thread(target=_send, daemon=True)
    t.start()


def send_msg(text):
    """Gửi tin nhắn text qua Telegram."""
    try:
        requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                      data={"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML"}, timeout=10)
    except Exception as e:
        print(f"[TG] ❌ {e}")


# ============================================================
# DRAWING (Full Screen optimized)
# ============================================================
def draw_skeleton(frame, kps):
    """Vẽ khung xương, tự động scale theo độ phân giải."""
    h, w = frame.shape[:2]
    thick = max(2, int(w / 400))
    r_big = max(6, int(w / 160))
    r_small = max(3, int(w / 250))

    for (i, j) in SKEL:
        if kps[i][2] > MIN_CONF and kps[j][2] > MIN_CONF:
            p1 = (int(kps[i][0]), int(kps[i][1]))
            p2 = (int(kps[j][0]), int(kps[j][1]))
            cv2.line(frame, p1, p2, COL_SKEL, thick, cv2.LINE_AA)

    for idx, kp in enumerate(kps):
        if kp[2] > MIN_CONF:
            pt = (int(kp[0]), int(kp[1]))
            if idx in KEY_JOINTS:
                cv2.circle(frame, pt, r_big, COL_JOINT, -1, cv2.LINE_AA)
                cv2.circle(frame, pt, r_big + 2, COL_WHITE, 1, cv2.LINE_AA)
            else:
                cv2.circle(frame, pt, r_small, COL_JOINT, -1, cv2.LINE_AA)


def draw_angle_vis(frame, kps, side):
    """Vẽ góc tại khớp gối."""
    if side == 'left':
        knee = kps[L_KNEE]
    else:
        knee = kps[R_KNEE]

    if knee[2] < MIN_CONF:
        return

    h, w = frame.shape[:2]
    x, y = int(knee[0]), int(knee[1])
    r = max(25, int(w / 40))
    fs = max(0.5, w / 1600)

    # Tính góc riêng chân này để hiển thị
    if side == 'left':
        hip, ankle = kps[L_HIP], kps[L_ANKLE]
    else:
        hip, ankle = kps[R_HIP], kps[R_ANKLE]

    if hip[2] > MIN_CONF and ankle[2] > MIN_CONF:
        a = np.array(hip[:2], dtype=float)
        b = np.array(knee[:2], dtype=float)
        c = np.array(ankle[:2], dtype=float)
        ba, bc = a - b, c - b
        cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        ang = float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

        cv2.ellipse(frame, (x, y), (r, r), 0, 0, int(ang), COL_ARC, 2, cv2.LINE_AA)
        cv2.putText(frame, f"{ang:.0f}", (x + r//2, y - r//2),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, COL_ARC, max(1, int(fs*2)), cv2.LINE_AA)


def draw_hud(frame, counter, fps):
    """Vẽ HUD font lớn cho Full Screen."""
    h, w = frame.shape[:2]
    s = w / 1280.0

    count = counter.count
    phase = counter.phase_label
    angle = counter.current_angle

    # --- Panel nền ---
    pw, ph = int(440 * s), int(350 * s)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + pw, 10 + ph), COL_BG, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (10, 10), (10 + pw, 10 + ph), (80, 80, 80), 2, cv2.LINE_AA)

    # Tiêu đề
    cv2.putText(frame, "HE THONG DEM SQUAT AI", (int(25*s), int(50*s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85*s, COL_CYAN, max(1, int(2*s)), cv2.LINE_AA)

    # SỐ LẦN (rất lớn)
    cv2.putText(frame, f"SO LAN: {count}", (int(25*s), int(115*s)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8*s, COL_GOLD, max(2, int(4*s)), cv2.LINE_AA)

    # TRẠNG THÁI
    phase_colors = {
        "LEN": COL_UP, "XUONG": COL_DOWN,
        "TU THE CHUA RO": (128, 128, 128),
        "DANG TIM NGUOI": (100, 180, 255),
    }
    pc = phase_colors.get(phase, COL_WHITE)
    cv2.putText(frame, f"Trang thai: {phase}", (int(25*s), int(165*s)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0*s, pc, max(2, int(3*s)), cv2.LINE_AA)

    # GÓC ĐẦU GỐI
    cv2.putText(frame, f"Goc dau goi: {angle:.1f}", (int(25*s), int(210*s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85*s, (180, 220, 255), max(1, int(2*s)), cv2.LINE_AA)

    # Trạng thái bottom
    if counter.current_phase == SquatPhase.DOWN:
        cv2.putText(frame, ">> DA XUONG SAU <<", (int(25*s), int(255*s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7*s, COL_DOWN, max(1, int(2*s)), cv2.LINE_AA)

    # Thanh tiến trình Telegram
    prog = (count % SEND_EVERY) / SEND_EVERY if SEND_EVERY > 0 else 0
    bx, by = int(25*s), int(285*s)
    bw, bh = int(390*s), int(24*s)
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (80, 80, 80), -1)
    cv2.rectangle(frame, (bx, by), (bx + int(bw * prog), by + bh), (0, 200, 255), -1)
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (120, 120, 120), 1)
    cv2.putText(frame, f"Gui Telegram: {count % SEND_EVERY}/{SEND_EVERY}", (bx + 8, by + int(17*s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5*s, COL_WHITE, max(1, int(1*s)), cv2.LINE_AA)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - int(180*s), int(45*s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8*s, COL_CYAN, max(1, int(2*s)), cv2.LINE_AA)

    # Phím tắt
    cv2.putText(frame, "Q=Thoat  R=Dat lai  F=Toan man hinh", (w - int(500*s), h - int(20*s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55*s, (120, 120, 120), max(1, int(1*s)), cv2.LINE_AA)


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Squat Counter Full Screen + Telegram")
    parser.add_argument("--source", default="0", help="0=webcam or video file path")
    parser.add_argument("--model", default=MODEL_PATH, help="YOLO11 pose model path")
    args = parser.parse_args()

    os.makedirs(SAVE_DIR, exist_ok=True)

    # Load YOLO11 Pose
    print(f"[INFO] Đang tải mô hình: {args.model}")
    model = YOLO(args.model)
    print("[INFO] ✅ Tải mô hình thành công!")

    # Mở nguồn video
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Không thể mở nguồn: {args.source}")
        return

    # Webcam HD
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Độ phân giải: {w}x{h}")

    # Full Screen
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # Khởi tạo SquatCounter
    counter = SquatCounter(stand_thresh=STAND_THRESH, bottom_thresh=BOTTOM_THRESH)

    # State
    deep_angle = 180.0
    fps = 0
    t_prev = time.time()
    is_fullscreen = True
    start_time = time.time()
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Telegram start
    if TELEGRAM_TOKEN != "YOUR_TOKEN":
        send_msg("🏋️ <b>Squat Counter khởi động!</b>\nChào Nghĩa, hãy bắt đầu tập luyện! 💪")

    print("[INFO] 🏋️ Bắt đầu! Nhấn q=Thoát, r=Reset, f=Fullscreen")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # FPS
        t_now = time.time()
        fps = 0.9 * fps + 0.1 / (t_now - t_prev + 1e-6)
        t_prev = t_now

        # YOLO Pose detection
        results = model(frame, conf=CONFIDENCE, verbose=False)

        person_found = results and len(results[0].keypoints) > 0 and len(results[0].keypoints.data) > 0

        if not person_found:
            counter.person_detected = False

        if person_found:
            all_kps = results[0].keypoints.data.cpu().numpy()
            all_boxes = results[0].boxes.xyxy.cpu().numpy() if results[0].boxes is not None else []

            # Chọn người có bounding box lớn nhất
            best_idx, best_area = 0, 0
            for idx, box in enumerate(all_boxes):
                area = (box[2] - box[0]) * (box[3] - box[1])
                if area > best_area:
                    best_area = area
                    best_idx = idx

            kps = all_kps[best_idx]

            # Vẽ bounding box
            if len(all_boxes) > 0:
                b = all_boxes[best_idx].astype(int)
                cv2.rectangle(frame, (b[0], b[1]), (b[2], b[3]), COL_BBOX, 2, cv2.LINE_AA)

            # Vẽ skeleton
            draw_skeleton(frame, kps)

            # Vẽ góc gối trái & phải
            draw_angle_vis(frame, kps, 'left')
            draw_angle_vis(frame, kps, 'right')

            # --- Đếm squat ---
            prev_count = counter.count
            counter.update(kps)

            # Ghi lại góc sâu nhất khi đang XUỐNG
            if counter.current_phase == SquatPhase.DOWN:
                if counter.current_angle < deep_angle:
                    deep_angle = counter.current_angle

        # ── Vẽ HUD TRƯỚC khi chụp ảnh (ảnh sẽ có đủ thông số tiếng Việt) ──
        draw_hud(frame, counter, fps)

        # Phát hiện squat mới → chụp và gửi ngay
        if person_found and counter.count > prev_count:
            elapsed = time.time() - start_time
            print(f"[COUNT] 🏋️ Squat #{counter.count} | "
                  f"Goc sau nhat: {deep_angle:.1f} | "
                  f"Thoi gian: {elapsed:.0f}s")

            if TELEGRAM_TOKEN != "YOUR_TOKEN":
                # Ghi đè 1 file duy nhất (tiết kiệm dung lượng)
                snap_path = os.path.join(SAVE_DIR, SNAP_FILE)
                cv2.imwrite(snap_path, frame)  # frame đã có HUD + skeleton
                caption = (
                    f"\U0001f4aa Tuyet voi! Nghia vua hoan thanh them 1 lan Squat!\n"
                    f"━━━━━━━━━━━━━━━\n"
                    f"\U0001f4ca Tong so lan hien tai: <b>{counter.count} lan</b>\n"
                    f"\U0001f4d0 Goc sau nhat: <b>{deep_angle:.1f}</b>\n"
                    f"━━━━━━━━━━━━━━━\n"
                    f"Tiep tuc co len Nghia!"
                )
                send_photo_bg(snap_path, caption)

            # Reset góc sâu nhất cho lượt mới
            deep_angle = 180.0

        # Hiển thị
        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            counter.reset()
            last_sent = 0
            deep_angle = 180.0
            deep_frame = None
            start_time = time.time()
            print("[INFO] 🔄 Đã reset bộ đếm!")
        elif key == ord('f'):
            is_fullscreen = not is_fullscreen
            prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, prop)

    # Kết thúc
    cap.release()
    cv2.destroyAllWindows()

    elapsed = time.time() - start_time
    if counter.count > 0 and TELEGRAM_TOKEN != "YOUR_TOKEN":
        send_msg(
            f"🏁 <b>KẾT THÚC BUỔI TẬP</b>\n"
            f"━━━━━━━━━━━━━━━\n"
            f"📊 Tổng squat: <b>{counter.count}</b>\n"
            f"⏱ Thời gian: <b>{elapsed:.0f} giây</b>\n"
            f"💪 Chúc mừng Nghĩa đã hoàn thành!"
        )

    print(f"\n{'='*40}")
    print(f"  📊 TỔNG KẾT: {counter.count} lần squat")
    print(f"  ⏱  Thời gian: {elapsed:.0f} giây")
    print(f"{'='*40}")


if __name__ == "__main__":
    main()
