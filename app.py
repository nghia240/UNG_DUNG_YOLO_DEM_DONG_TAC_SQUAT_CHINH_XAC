import streamlit as st
import cv2
import numpy as np
import tempfile
import time
from pathlib import Path
import sys

# Thêm src vào path
sys.path.insert(0, str(Path(__file__).parent))

from src.detection.pose_detector import PoseDetector
from src.counting.squat_counter import SquatCounter
from src.utils.visualizer import draw_skeleton, draw_hud, draw_bbox
from src.utils.video_utils import VideoStream

# --- Page Config ---
st.set_page_config(
    page_title="AI Squat Counter - YOLO11",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 20px;
        border-radius: 15px;
        border: 1px solid #3e4150;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    [data-testid="stMetricValue"] {
        font-size: 4rem !important;
        font-weight: 800 !important;
        color: #00ff88 !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 1.2rem !important;
    }
    .phase-badge {
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
        text-align: center;
        display: inline-block;
        margin-bottom: 10px;
    }
    .phase-standing { background-color: #2ecc71; color: white; }
    .phase-descending { background-color: #3498db; color: white; }
    .phase-bottom { background-color: #e74c3c; color: white; }
    .phase-ascending { background-color: #f1c40f; color: black; }
    .phase-invalid { background-color: #95a5a6; color: white; }
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.title("🎮 Điều Khiển")
page = st.sidebar.radio("Chọn trang:", ["🏠 Dashboard", "🏋️ Tập Luyện (Train)"])

if page == "🏠 Dashboard":
    st.sidebar.markdown("---")
    with st.sidebar.expander("⚙️ Cấu Hình Nâng Cao"):
        model_option = st.selectbox(
            "Chọn mô hình",
            ["yolo11n-pose.pt", "models/weights/best.pt"],
            index=0
        )
        conf_threshold = st.slider("Độ tin cậy (Confidence)", 0.0, 1.0, 0.5, 0.05)
        stand_thresh = st.slider("Góc Đứng (Stand Threshold)", 140, 180, 160, 5)
        bottom_thresh = st.slider("Góc Xuống (Bottom Threshold)", 60, 110, 90, 5)

    with st.sidebar.expander("🔔 Thông Báo (Gmail/Telegram)"):
        noti_type = st.selectbox("Loại thông báo", ["Tắt", "Telegram", "Gmail"])
        
        # Khởi tạo biến để tránh lỗi NameError
        bot_token = ""
        chat_id = ""
        gmail_sender = ""
        gmail_password = ""
        gmail_receiver = ""
        
        if noti_type == "Telegram":
            bot_token = st.text_input("Bot Token", type="password", help="Lấy từ @BotFather")
            chat_id = st.text_input("Chat ID", help="Dùng @userinfobot để lấy ID")
        elif noti_type == "Gmail":
            gmail_sender = st.text_input("Email gửi (Gmail)", placeholder="your-email@gmail.com")
            gmail_password = st.text_input("Mật khẩu ứng dụng", type="password", help="Gmail App Password (16 ký tự)")
            gmail_receiver = st.text_input("Email nhận", placeholder="recipient@email.com")

    st.sidebar.subheader("🚀 Bắt Đầu")
    source_option = st.sidebar.radio("Chọn nguồn vào:", ["Upload Video", "Sử dụng Webcam"])
    
    uploaded_file = None
    if source_option == "Upload Video":
        uploaded_file = st.sidebar.file_uploader("Chọn file video...", type=["mp4", "mov", "avi"])
    
    run_button = st.sidebar.button("🔥 BẮT ĐẦU PHÂN TÍCH", use_container_width=True)

    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Thống kê nhanh")
    sidebar_count = st.sidebar.empty()
    sidebar_phase = st.sidebar.empty()
    sidebar_angle = st.sidebar.empty()
    
    sidebar_count.write("Đã tập: 0 lần")
    sidebar_phase.write("Trạng thái: STANDING")
    sidebar_angle.write("Góc gối: 180.0°")
else:
    st.sidebar.markdown("---")
    st.sidebar.warning("Trang này dùng để huấn luyện lại mô hình với dữ liệu mới.")

# --- Main UI ---
if page == "🏠 Dashboard":
    # Khởi tạo session state cho kết quả
    if 'last_results' not in st.session_state:
        st.session_state.last_results = None

    # --- Layout: Metrics (Left) | Video (Right) ---
    col_metrics, col_video = st.columns([1, 3])

    with col_metrics:
        count_placeholder = st.empty()
        count_placeholder.metric("SỐ LẦN", "0")
        
        st.markdown("<br>", unsafe_allow_html=True)
        phase_placeholder = st.empty()
        phase_placeholder.metric("TRẠNG THÁI", "STANDING")
        
        st.markdown("<br>", unsafe_allow_html=True)
        angle_placeholder = st.empty()
        angle_placeholder.metric("GÓC GỐI", "0.0°")

    with col_video:
        video_placeholder = st.empty()

    # --- Processing Logic ---
    if run_button:
        # Xử lý logic Dashboard
        if source_option == "Upload Video" and uploaded_file is None:
            st.warning("Vui lòng upload video trước.")
        else:
            # Load model
            try:
                detector = PoseDetector(model_path=model_option, conf=conf_threshold)
                counter = SquatCounter(stand_thresh=stand_thresh, bottom_thresh=bottom_thresh)
            except Exception as e:
                st.error(f"Lỗi load model: {e}")
                st.stop()

            # Input source
            if source_option == "Sử dụng Webcam":
                stream = VideoStream(0)
            else:
                tfile = tempfile.NamedTemporaryFile(delete=False)
                tfile.write(uploaded_file.read())
                cap = cv2.VideoCapture(tfile.name)

            # Video display placeholder
            video_placeholder = st.empty()
            
            # Stats history
            history = {"angles": [], "counts": [], "times": []}
            start_time = time.time()
            frame_count = 0

            while True:
                if source_option == "Sử dụng Webcam":
                    ret, frame = stream.read()
                else:
                    ret, frame = cap.read()
                
                if not ret:
                    break

                frame_count += 1
                
                # Detect
                persons = detector.detect(frame)
                
                # Convert to RGB for Streamlit
                display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                if persons:
                    persons.sort(key=lambda x: (x['bbox'][2]-x['bbox'][0]) * (x['bbox'][3]-x['bbox'][1]), reverse=True)
                    main_person = persons[0]
                    
                    counter.update(main_person['keypoints'])
                    
                    # Visualizer (Draw on RGB frame)
                    draw_skeleton(display_frame, main_person['keypoints'])
                    draw_bbox(display_frame, main_person['bbox'], label="Target")
                    
                    # Update UI stats every 2 frames to save CPU
                    if frame_count % 2 == 0:
                        count_placeholder.metric("SỐ LẦN", f"{counter.count}")
                        
                        label = counter.phase_label
                        if label == "INVALID POSE":
                            phase_class = "phase-invalid"
                            label = "⚠️ POSE LỖI"
                        else:
                            phase_class = f"phase-{counter.current_phase.value.lower()}"
                        
                        phase_placeholder.markdown(f'<div class="phase-badge {phase_class}">{label}</div>', unsafe_allow_html=True)
                        angle_placeholder.metric("GÓC GỐI", f"{counter.current_angle:.1f}°")

                        # Cập nhật sidebar
                        sidebar_count.write(f"Đã tập: {counter.count} lần")
                        sidebar_phase.write(f"Trạng thái: {label}")
                        sidebar_angle.write(f"Góc gối: {counter.current_angle:.1f}°")
                    
                    history["angles"].append(counter.current_angle)
                    history["counts"].append(counter.count)
                    history["times"].append(time.time() - start_time)

                # Display frame
                video_placeholder.image(display_frame, channels="RGB", use_container_width=True)

            if source_option == "Sử dụng Webcam":
                stream.stop()
            else:
                cap.release()
            
            # Lưu kết quả vào session_state để hiển thị sau khi loop kết thúc
            if history["angles"]:
                _, img_encoded = cv2.imencode('.jpg', cv2.cvtColor(display_frame, cv2.COLOR_RGB2BGR))
                st.session_state.last_results = {
                    "count": counter.count,
                    "time": history['times'][-1] if history['times'] else 0,
                    "min_angle": min(history['angles']) if history['angles'] else 0,
                    "times": history['times'],
                    "angles": history['angles'],
                    "img_bytes": img_encoded.tobytes()
                }
            st.success("✅ Đã hoàn thành phân tích!")
            st.rerun() # Tự động làm mới để hiển thị kết quả cố định

    # --- Hiển thị kết quả từ Session State (Cố định sau khi chạy xong) ---
    if st.session_state.last_results:
        res = st.session_state.last_results
        st.markdown("---")
        st.subheader("📈 Kết Quả Phân Tích")
        
        col_res1, col_res2 = st.columns(2)
        with col_res1:
            # Biểu đồ
            import pandas as pd
            chart_data = pd.DataFrame({
                "Thời gian (s)": res["times"],
                "Góc đầu gối (°)": res["angles"]
            }).set_index("Thời gian (s)")
            st.line_chart(chart_data)
        
        with col_res2:
            # Tóm tắt và ảnh cuối
            st.image(res["img_bytes"], caption="Khung hình phân tích cuối cùng", use_container_width=True)
            
            summary = f"""
            # SQUAT ANALYSIS REPORT
            - Tổng số lần: {res['count']}
            - Thời gian tập: {res['time']:.1f} giây
            - Góc xuống sâu nhất: {res['min_angle']:.1f}°
            """
            st.markdown(summary)
            st.download_button("Tải Báo Cáo (.txt)", summary, file_name="squat_report.txt")

        # --- Gửi thông báo (Gmail/Telegram) ---
        can_send = False
        if noti_type == "Telegram" and bot_token and chat_id:
            can_send = True
        elif noti_type == "Gmail" and gmail_sender and gmail_password and gmail_receiver:
            can_send = True

        if can_send:
            if st.button(f"📤 Gửi kết quả về {noti_type}"):
                import requests
                try:
                    with st.spinner("Đang gửi..."):
                        msg_text = f"🏋️ BÁO CÁO TẬP LUYỆN\n- Số lần: {res['count']}\n- Thời gian: {res['time']:.1f}s\n- Góc sâu nhất: {res['min_angle']:.1f}°"
                        
                        if noti_type == "Telegram":
                            # Gửi tin nhắn text
                            url_msg = f"https://api.telegram.org/bot{bot_token}/sendMessage"
                            requests.post(url_msg, data={"chat_id": chat_id, "text": msg_text})
                            # Gửi ảnh
                            url_img = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
                            requests.post(url_img, data={"chat_id": chat_id}, files={"photo": res["img_bytes"]})
                        
                        elif noti_type == "Gmail":
                            import smtplib
                            from email.mime.multipart import MIMEMultipart
                            from email.mime.text import MIMEText
                            from email.mime.image import MIMEImage

                            email_msg = MIMEMultipart()
                            email_msg['From'] = gmail_sender
                            email_msg['To'] = gmail_receiver
                            email_msg['Subject'] = "🏋️ AI Squat Counter - Báo cáo tập luyện"
                            email_msg.attach(MIMEText(msg_text, 'plain'))

                            img = MIMEImage(res["img_bytes"])
                            img.add_header('Content-Disposition', 'attachment', filename="squat_result.jpg")
                            email_msg.attach(img)

                            server = smtplib.SMTP('smtp.gmail.com', 587)
                            server.starttls()
                            server.login(gmail_sender, gmail_password)
                            server.sendmail(gmail_sender, gmail_receiver, email_msg.as_string())
                            server.quit()
                        
                        st.success(f"✅ Đã gửi về {noti_type} thành công!")
                except Exception as e:
                    st.error(f"Lỗi khi gửi: {e}")

else:
    # --- Training Page ---
    st.title("🚀 Huấn Luyện Mô Hình (Training)")
    st.markdown("Bạn có thể cấu hình và bắt đầu quá trình fine-tune mô hình YOLO11 tại đây.")
    
    col1, col2 = st.columns(2)
    with col1:
        epochs = st.number_input("Số Epochs", 1, 300, 50)
        batch_size = st.selectbox("Batch Size", [4, 8, 16, 32, 64], index=2)
    with col2:
        img_size = st.number_input("Image Size", 320, 1280, 640, step=32)
        device = st.text_input("Device (cpu, cuda, 0)", "cpu")
        
    st.info("⚠️ Lưu ý: Bạn cần có dataset trong thư mục `dataset/` đúng định dạng YOLO trước khi train.")
    
    if st.button("🔥 Bắt đầu Huấn Luyện"):
        import subprocess
        import sys
        
        cmd = [
            sys.executable, "scripts/train.py",
            "--epochs", str(epochs),
            "--batch", str(batch_size),
            "--imgsz", str(img_size),
            "--device", device
        ]
        
        with st.status("Đang huấn luyện mô hình...", expanded=True) as status:
            st.write("Running command: " + " ".join(cmd))
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            
            # Đọc output real-time
            for line in process.stdout:
                st.text(line.strip())
            
            process.wait()
            if process.returncode == 0:
                status.update(label="✅ Huấn luyện hoàn tất!", state="complete")
                st.success("Mô hình mới đã được lưu tại `models/weights/best.pt`")
            else:
                status.update(label="❌ Lỗi trong quá trình huấn luyện", state="error")
                st.error("Kiểm tra lại dataset hoặc cấu hình phần cứng.")
