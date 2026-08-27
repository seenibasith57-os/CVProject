"""
🛡️ MaskVision AI - Intelligent Face Mask Detection System
Streamlit Web Dashboard Application
Usage:
    streamlit run app.py
"""

import os
import cv2
import time
import numpy as np
import pandas as pd
import subprocess
import shutil
from PIL import Image
from datetime import datetime
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def convert_to_h264(input_path, output_path):
    """
    Converts video to browser-compatible H.264 MP4 format (libx264 / yuv420p)
    so HTML5 video player in modern browsers (Chrome, Edge, Firefox) can play it natively.
    """
    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_exe = None

    if ffmpeg_exe:
        try:
            cmd = [
                ffmpeg_exe, "-y",
                "-i", input_path,
                "-vcodec", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", "23",
                "-preset", "fast",
                output_path
            ]
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                return output_path
        except Exception as e:
            print(f"[WARN] H.264 ffmpeg conversion failed: {e}")

    return input_path


# ─── 1. Streamlit Page Configuration ──────────────────────────────────────────
st.set_page_config(
    page_title="MaskVision AI - Intelligent Face Mask Detection",
    page_icon="😷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── 2. Global Model & Path Constants ─────────────────────────────────────────
MODEL_PATH_H5    = "models/mask_detector.h5"
MODEL_PATH_KERAS = "models/mask_detector.keras"
FACE_PROTO       = "face_detector/deploy.prototxt"
FACE_WEIGHTS     = "face_detector/res10_300x300_ssd_iter_140000.caffemodel"
IMG_SIZE         = (224, 224)

COLOR_MASK       = (0, 200, 80)    # Green in BGR
COLOR_NO_MASK    = (0, 60, 220)   # Red in BGR

# ─── 3. Custom Modern Dark-Themed Styling ─────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Main Background */
    .stApp {
        background-color: #0b0f19;
        color: #f3f4f6;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    
    /* Headers & Titles */
    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2px;
    }
    
    .hero-subtitle {
        color: #9ca3af;
        font-size: 1.05rem;
        font-weight: 500;
        margin-bottom: 24px;
    }
    
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(17, 24, 39, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 22px;
        margin-bottom: 20px;
        transition: transform 0.2s ease;
    }
    
    .glass-card h3 {
        color: #60a5fa;
        font-size: 1.25rem;
        font-weight: 700;
        margin-top: 0;
        margin-bottom: 8px;
    }
    
    .glass-card p {
        color: #9ca3af;
        font-size: 0.95rem;
        margin-bottom: 0;
    }

    /* Metric Card Custom Overrides */
    div[data-testid="stMetricValue"] {
        font-size: 1.9rem !important;
        font-weight: 800 !important;
        color: #f3f4f6 !important;
    }
    
    /* Status Pills */
    .status-pill-ready {
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.88rem;
    }

    .status-pill-missing {
        display: inline-block;
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.88rem;
    }

    /* Table styling */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ─── 4. Caching & Model Loading Logic ─────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_ai_models():
    """
    Loads OpenCV DNN Face Detector and MobileNetV2 Keras Mask Detector.
    Returns (face_net, mask_net, error_message).
    """
    if not os.path.exists(FACE_PROTO) or not os.path.exists(FACE_WEIGHTS):
        return None, None, f"Missing OpenCV face detector files in '{FACE_PROTO}' or '{FACE_WEIGHTS}'."

    model_path = None
    if os.path.exists(MODEL_PATH_H5):
        model_path = MODEL_PATH_H5
    elif os.path.exists(MODEL_PATH_KERAS):
        model_path = MODEL_PATH_KERAS
    else:
        return None, None, f"Mask classification model file missing at '{MODEL_PATH_H5}'."

    try:
        face_net = cv2.dnn.readNet(FACE_PROTO, FACE_WEIGHTS)
        mask_net = load_model(model_path)
        return face_net, mask_net, None
    except Exception as e:
        return None, None, f"Failed to load AI models: {str(e)}"

face_net, mask_net, model_err = load_ai_models()

# ─── 5. Initialize Session State ──────────────────────────────────────────────
if "detection_history" not in st.session_state:
    st.session_state["detection_history"] = []

if "latest_prediction" not in st.session_state:
    st.session_state["latest_prediction"] = None


# ─── Centroid Face Tracker for Video Streams ──────────────────────────────────
class CentroidTracker:
    def __init__(self, max_disappeared=60, max_distance=200, min_track_frames=5):
        self.next_object_id = 1
        self.objects = {}         # obj_id -> (cX, cY)
        self.bboxes = {}          # obj_id -> (x1, y1, x2, y2)
        self.disappeared = {}     # obj_id -> frame count
        self.frame_counts = {}    # obj_id -> total frame count seen
        self.no_mask_consec = {}  # obj_id -> frame count
        self.mask_consec = {}     # obj_id -> frame count
        self.final_status = {}    # obj_id -> "MASK" or "NO MASK"
        self.all_seen_ids = set() # set of all unique obj_ids seen
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.min_track_frames = min_track_frames

    def register(self, centroid, bbox):
        obj_id = self.next_object_id
        self.objects[obj_id] = centroid
        self.bboxes[obj_id] = bbox
        self.disappeared[obj_id] = 0
        self.frame_counts[obj_id] = 1
        self.no_mask_consec[obj_id] = 0
        self.mask_consec[obj_id] = 0
        self.all_seen_ids.add(obj_id)
        self.next_object_id += 1
        return obj_id

    def deregister(self, obj_id):
        del self.objects[obj_id]
        del self.bboxes[obj_id]
        del self.disappeared[obj_id]

    def update(self, rects):
        if len(rects) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return {}

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for i, (x1, y1, x2, y2) in enumerate(rects):
            cX = int((x1 + x2) / 2.0)
            cY = int((y1 + y2) / 2.0)
            input_centroids[i] = (cX, cY)

        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i], rects[i])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            D = np.linalg.norm(np.array(object_centroids)[:, np.newaxis] - input_centroids, axis=2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance:
                    continue

                obj_id = object_ids[row]
                self.objects[obj_id] = input_centroids[col]
                self.bboxes[obj_id] = rects[col]
                self.disappeared[obj_id] = 0
                self.frame_counts[obj_id] = self.frame_counts.get(obj_id, 0) + 1

                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(0, D.shape[0])) - used_rows
            unused_cols = set(range(0, D.shape[1])) - used_cols

            if D.shape[0] >= D.shape[1]:
                for row in unused_rows:
                    obj_id = object_ids[row]
                    self.disappeared[obj_id] += 1
                    if self.disappeared[obj_id] > self.max_disappeared:
                        self.deregister(obj_id)
            else:
                for col in unused_cols:
                    self.register(input_centroids[col], rects[col])

        active_bboxes = {}
        for obj_id in self.objects:
            if self.disappeared[obj_id] == 0:
                active_bboxes[obj_id] = self.bboxes[obj_id]
        return active_bboxes


# ─── 6. Multi-Scale Face Detection & Pipeline Core Function ─────────────────────
def detect_faces_multiscale(image_bgr, face_net, conf_threshold=0.50):
    """
    Performs multi-scale face detection with aspect-ratio validation to eliminate
    non-face noise (e.g. jeans/legs/clothes). Applies Non-Maximum Suppression (NMS).
    """
    if face_net is None:
        return []

    h, w = image_bgr.shape[:2]
    boxes = []
    confidences = []

    # Enforce strict confidence threshold (minimum 0.45) to prevent noise on clothing
    effective_thresh = max(0.45, conf_threshold)

    scales = [(300, 300)]
    if max(h, w) > 500:
        scales.append((600, 600))

    for (scale_w, scale_h) in scales:
        blob = cv2.dnn.blobFromImage(image_bgr, 1.0, (scale_w, scale_h), (104.0, 177.0, 123.0))
        face_net.setInput(blob)
        detections = face_net.forward()

        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < effective_thresh:
                continue

            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            bw = x2 - x1
            bh = y2 - y1

            # 1. Size filtering: human face box must be at least 20x20 pixels
            if bw < 20 or bh < 20:
                continue

            # 2. Aspect Ratio filtering: human face width/height ratio is typically 0.55 to 1.35
            # Non-face noise like jeans/legs are elongated vertical rectangles (width/height ratio < 0.50)
            aspect_ratio = bw / float(bh)
            if aspect_ratio < 0.55 or aspect_ratio > 1.35:
                continue

            boxes.append([x1, y1, bw, bh])
            confidences.append(conf)

    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=effective_thresh, nms_threshold=0.3)
    final_rects = []
    if len(indices) > 0:
        for idx in indices.flatten():
            bx, by, bw, bh = boxes[idx]
            final_rects.append((bx, by, bx + bw, by + bh))

    return final_rects


def run_detection_pipeline(image_bgr, conf_threshold=0.50):
    """
    Processes image through multi-scale OpenCV Face Detector & trained MobileNetV2 Mask Classifier.
    Returns (annotated_bgr, total_faces, mask_count, no_mask_count, face_details, avg_confidence).
    """
    if face_net is None or mask_net is None:
        return image_bgr, 0, 0, 0, [], 0.0

    h, w = image_bgr.shape[:2]
    rects = detect_faces_multiscale(image_bgr, face_net, conf_threshold=conf_threshold)

    mask_count = 0
    no_mask_count = 0
    total_faces = 0
    face_details = []
    conf_scores = []
    annotated = image_bgr.copy()

    for (x1, y1, x2, y2) in rects:
        # Add 10% padding for better face context
        pad_w = int((x2 - x1) * 0.10)
        pad_h = int((y2 - y1) * 0.10)
        px1 = max(0, x1 - pad_w)
        py1 = max(0, y1 - pad_h)
        px2 = min(w - 1, x2 + pad_w)
        py2 = min(h - 1, y2 + pad_h)

        face_roi = image_bgr[py1:py2, px1:px2]
        if face_roi.size == 0:
            continue

        total_faces += 1
        face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)

        # Preprocess crop for MobileNetV2 Model (RGB format)
        face_prep = cv2.resize(face_rgb, IMG_SIZE)
        face_prep = img_to_array(face_prep).astype("float32")
        face_prep = preprocess_input(face_prep)
        face_prep = np.expand_dims(face_prep, axis=0)

        # Execute prediction
        preds = mask_net.predict(face_prep, verbose=0)[0]
        with_mask_prob = float(preds[0])
        without_mask_prob = float(preds[1])

        if with_mask_prob > without_mask_prob:
            label = "MASK"
            color = COLOR_MASK
            mask_count += 1
            confidence = with_mask_prob
        else:
            label = "NO MASK"
            color = COLOR_NO_MASK
            no_mask_count += 1
            confidence = without_mask_prob

        conf_scores.append(confidence)

        # Bounding box & Text rendering
        thickness = max(2, int(round(min(h, w) / 300)))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        lbl_text = f"{label} {confidence * 100:.1f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.45, min(0.75, w / 750))
        (tw, th), _ = cv2.getTextSize(lbl_text, font, scale, 1)
        ly = max(y1 - th - 10, 0)
        cv2.rectangle(annotated, (x1, ly), (x1 + tw + 10, ly + th + 8), color, -1)
        cv2.putText(annotated, lbl_text, (x1 + 5, ly + th + 3), font, scale, (255, 255, 255), 1, cv2.LINE_AA)

        face_details.append({
            "id": total_faces,
            "label": label,
            "confidence": round(confidence * 100, 1),
            "crop": face_rgb
        })

    avg_conf = round(float(np.mean(conf_scores)) * 100, 1) if conf_scores else 0.0

    return annotated, total_faces, mask_count, no_mask_count, face_details, avg_conf


# ─── 7. Sidebar Navigation & Global Controls ──────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/medical-mask.png", width=64)
    st.markdown("## **MaskVision AI**")
    st.caption("Intelligent Face Mask Detection System")
    st.markdown("---")

    # Navigation Radio
    nav_choice = st.radio(
        "**Navigation**",
        [
            "🏠 Dashboard",
            "📷 Image Detection",
            "📹 Live Camera",
            "🎥 Video Detection",
            "📊 Analytics",
            "ℹ️ Model Info",
            "ℹ️ About"
        ]
    )

    st.markdown("---")
    st.markdown("### ⚙️ Detection Settings")

    # Sidebar Confidence Threshold Slider
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.99,
        value=0.50,
        step=0.01,
        help="Adjust minimum confidence required for face detection & classification."
    )

    st.markdown("---")
    if model_err:
        st.markdown('<span class="status-pill-missing">🔴 Engine Offline</span>', unsafe_allow_html=True)
        st.caption(f"Error: {model_err}")
    else:
        st.markdown('<span class="status-pill-ready">🟢 AI Engine Ready</span>', unsafe_allow_html=True)
        st.caption("MobileNetV2 + OpenCV Caffe SSD")


# ─── 8. Main Top Banner Header ────────────────────────────────────────────────
st.markdown('<h1 class="hero-title">MaskVision AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-subtitle">Intelligent Face Mask Detection System</p>', unsafe_allow_html=True)


# Helper function to display metrics bar
def render_metrics_bar(total, mask, no_mask, avg_conf):
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("👤 Faces Detected", total)
    m2.metric("😷 Wearing Mask", mask)
    m3.metric("❌ Without Mask", no_mask)
    m4.metric("🎯 Avg Confidence", f"{avg_conf:.1f}%" if avg_conf > 0 else "N/A")


# ─── 9. PAGE 1: 🏠 DASHBOARD ───────────────────────────────────────────────────
if nav_choice == "🏠 Dashboard":
    st.markdown("""
    <div class="glass-card">
        <h3>System Overview</h3>
        <p>MaskVision AI provides real-time automated face mask compliance detection using deep transfer learning (MobileNetV2) and OpenCV Caffe SSD face detection.</p>
    </div>
    """, unsafe_allow_html=True)

    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.markdown("""
        <div class="glass-card">
            <h3>📷 Single Image Analysis</h3>
            <p>Upload JPG/PNG images to perform multi-face detection, bounding box overlay, and per-face confidence analysis.</p>
        </div>
        """, unsafe_allow_html=True)
    with col_info2:
        st.markdown("""
        <div class="glass-card">
            <h3>📹 Live Camera Mode</h3>
            <p>Capture snapshot images from your webcam or stream frames to evaluate mask adherence instantly.</p>
        </div>
        """, unsafe_allow_html=True)
    with col_info3:
        st.markdown("""
        <div class="glass-card">
            <h3>🎥 Video Stream Audit</h3>
            <p>Process MP4/AVI files frame-by-frame, aggregating face detections across video frames with video export.</p>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("📊 Session Detection Summary")

    latest = st.session_state["latest_prediction"]

    if latest is None:
        st.info("No detection data available")
    else:
        st.caption(f"Last updated: {latest['timestamp']} ({latest['mode']})")
        render_metrics_bar(
            latest["total_faces"],
            latest["mask_count"],
            latest["no_mask_count"],
            latest["avg_confidence"]
        )

    st.markdown("---")
    st.subheader("🚀 Quick Actions")
    q1, q2, q3 = st.columns(3)
    with q1:
        if st.button("📷 Open Image Detector", use_container_width=True):
            st.info("Select '📷 Image Detection' from the sidebar menu.")
    with q2:
        if st.button("📹 Launch Live Camera", use_container_width=True):
            st.info("Select '📹 Live Camera' from the sidebar menu.")
    with q3:
        if st.button("🎥 Process Video File", use_container_width=True):
            st.info("Select '🎥 Video Detection' from the sidebar menu.")


# ─── 10. PAGE 2: 📷 IMAGE DETECTION ───────────────────────────────────────────
elif nav_choice == "📷 Image Detection":
    st.subheader("📷 Image Face Mask Detection")
    st.write("Upload an image to detect faces and classify mask usage.")

    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        help="Supported formats: JPG, JPEG, PNG, WEBP, BMP"
    )

    if uploaded_file is not None:
        try:
            file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if image_bgr is None:
                st.error("⚠️ Failed to load image. The file format may be corrupted or unsupported.")
            else:
                annotated_bgr, total_faces, mask_cnt, no_mask_cnt, face_details, avg_conf = run_detection_pipeline(
                    image_bgr, conf_threshold=conf_threshold
                )

                if total_faces == 0:
                    st.warning("⚠️ No face detected. Please upload a clearer image containing a visible face.")
                    col_orig, _ = st.columns(2)
                    with col_orig:
                        st.write("**Uploaded Image**")
                        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
                else:
                    # Render side-by-side comparison
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Original Image**")
                        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

                    with col2:
                        st.write("**Annotated Detection Result**")
                        st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

                    st.markdown("---")
                    st.subheader("📈 Detection Metrics")
                    render_metrics_bar(total_faces, mask_cnt, no_mask_cnt, avg_conf)

                    # Store in session state
                    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    run_data = {
                        "timestamp": timestamp_str,
                        "mode": "Image Detection",
                        "total_faces": total_faces,
                        "mask_count": mask_cnt,
                        "no_mask_count": no_mask_cnt,
                        "avg_confidence": avg_conf
                    }
                    st.session_state["latest_prediction"] = run_data
                    st.session_state["detection_history"].insert(0, run_data)

                    # Breakdown of crops
                    st.markdown("---")
                    st.subheader("👤 Detected Face Breakdown")
                    cols = st.columns(min(4, max(1, len(face_details))))
                    for idx, face in enumerate(face_details):
                        with cols[idx % len(cols)]:
                            st.image(
                                face["crop"],
                                caption=f"Face #{face['id']}\n{face['label']}\nConfidence: {face['confidence']}%",
                                use_container_width=True
                            )
        except Exception as e:
            st.error(f"An error occurred while processing the image: {str(e)}")


# ─── 11. PAGE 3: 📹 LIVE CAMERA ───────────────────────────────────────────────
elif nav_choice == "📹 Live Camera":
    st.subheader("📹 Live Camera / Webcam Detection")

    tab_snap, tab_stream = st.tabs(["📸 Camera Snapshot", "🔴 Continuous Stream"])

    with tab_snap:
        st.write("Capture a photo using your device webcam for mask detection.")
        camera_file = st.camera_input("Take a photo")

        if camera_file is not None:
            bytes_data = camera_file.getvalue()
            nparr = np.frombuffer(bytes_data, np.uint8)
            frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame_bgr is not None:
                annotated_bgr, total_faces, mask_cnt, no_mask_cnt, face_details, avg_conf = run_detection_pipeline(
                    frame_bgr, conf_threshold=conf_threshold
                )

                if total_faces == 0:
                    st.warning("⚠️ No face detected. Please position your face clearly in front of the camera.")
                    st.image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
                else:
                    st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
                    render_metrics_bar(total_faces, mask_cnt, no_mask_cnt, avg_conf)

                    if no_mask_cnt > 0:
                        st.error(f"⚠️ SAFETY VIOLATION DETECTED: {no_mask_cnt} person(s) without mask!")
                    else:
                        st.success("✅ COMPLIANT: All detected faces are wearing masks.")

                    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    run_data = {
                        "timestamp": timestamp_str,
                        "mode": "Webcam Snapshot",
                        "total_faces": total_faces,
                        "mask_count": mask_cnt,
                        "no_mask_count": no_mask_cnt,
                        "avg_confidence": avg_conf
                    }
                    st.session_state["latest_prediction"] = run_data
                    st.session_state["detection_history"].insert(0, run_data)

    with tab_stream:
        st.write("OpenCV live stream feed (runs locally on device camera).")
        run_stream = st.checkbox("Start Webcam Stream", value=False)
        frame_holder = st.empty()

        if run_stream:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Unable to access local webcam device.")
            else:
                st.info("Live feed active. Uncheck 'Start Webcam Stream' to stop.")
                while run_stream:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Failed to read frame from camera stream.")
                        break

                    annotated_frame, total_f, mask_c, nomask_c, _, avg_c = run_detection_pipeline(
                        frame, conf_threshold=conf_threshold
                    )
                    frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    frame_holder.image(frame_rgb, channels="RGB", use_container_width=True)
                    time.sleep(0.03)

                cap.release()
                frame_holder.empty()


# ─── 12. PAGE 4: 🎥 VIDEO DETECTION ───────────────────────────────────────────
elif nav_choice == "🎥 Video Detection":
    st.subheader("🎥 Video File Detection")
    st.write("Upload a video clip to process frames through the mask detection model.")

    video_file = st.file_uploader("Upload video file", type=["mp4", "avi", "mov"])

    if video_file is not None:
        t_stamp = int(time.time())
        in_path = f"temp_input_{t_stamp}.mp4"
        raw_out_path = f"temp_raw_{t_stamp}.mp4"
        final_out_path = f"temp_final_{t_stamp}.mp4"

        try:
            with open(in_path, "wb") as f:
                f.write(video_file.read())

            cap = cv2.VideoCapture(in_path)
            if not cap.isOpened():
                st.error("Unable to open uploaded video file.")
            else:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

                st.info(f"Video Specs: {width}x{height} | {fps:.1f} FPS | Total Frames: {total_frames}")

                fourcc = cv2.VideoWriter_fourcc(*'avc1')
                out_writer = cv2.VideoWriter(raw_out_path, fourcc, fps, (width, height))
                if not out_writer.isOpened():
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out_writer = cv2.VideoWriter(raw_out_path, fourcc, fps, (width, height))

                progress_bar = st.progress(0.0)
                status_box = st.empty()

                tracker = CentroidTracker(max_disappeared=60, max_distance=200, min_track_frames=5)
                frame_count = 0
                total_detections_sum = 0
                mask_detections_sum = 0
                no_mask_detections_sum = 0
                conf_list = []

                start_t = time.time()

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_count += 1

                    h, w = frame.shape[:2]
                    rects = detect_faces_multiscale(frame, face_net, conf_threshold=conf_threshold)

                    active_objects = tracker.update(rects)
                    annotated_frame = frame.copy()

                    f_cnt = len(active_objects)
                    total_detections_sum += f_cnt

                    for obj_id, (x1, y1, x2, y2) in active_objects.items():
                        pad_w = int((x2 - x1) * 0.10)
                        pad_h = int((y2 - y1) * 0.10)
                        px1 = max(0, x1 - pad_w)
                        py1 = max(0, y1 - pad_h)
                        px2 = min(w - 1, x2 + pad_w)
                        py2 = min(h - 1, y2 + pad_h)

                        face_roi = frame[py1:py2, px1:px2]
                        if face_roi.size == 0:
                            continue

                        face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
                        face_prep = cv2.resize(face_rgb, IMG_SIZE)
                        face_prep = img_to_array(face_prep).astype("float32")
                        face_prep = preprocess_input(face_prep)
                        face_prep = np.expand_dims(face_prep, axis=0)

                        preds = mask_net.predict(face_prep, verbose=0)[0]
                        with_mask_prob = float(preds[0])
                        without_mask_prob = float(preds[1])

                        if with_mask_prob > without_mask_prob:
                            label = "MASK"
                            color = COLOR_MASK
                            mask_detections_sum += 1
                            confidence = with_mask_prob
                            tracker.mask_consec[obj_id] = tracker.mask_consec.get(obj_id, 0) + 1
                            if tracker.mask_consec[obj_id] >= 3:
                                tracker.final_status[obj_id] = "MASK"
                        else:
                            label = "NO MASK"
                            color = COLOR_NO_MASK
                            no_mask_detections_sum += 1
                            confidence = without_mask_prob
                            tracker.no_mask_consec[obj_id] = tracker.no_mask_consec.get(obj_id, 0) + 1
                            if tracker.no_mask_consec[obj_id] >= 3:
                                tracker.final_status[obj_id] = "NO MASK"

                        conf_list.append(confidence)

                        # Bounding box & Text rendering
                        thickness = max(2, int(round(min(h, w) / 300)))
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)

                        lbl_text = f"P#{obj_id} | {label} {confidence * 100:.0f}%"
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        scale = max(0.45, min(0.75, w / 750))
                        (tw, th), _ = cv2.getTextSize(lbl_text, font, scale, 1)
                        ly = max(y1 - th - 10, 0)
                        cv2.rectangle(annotated_frame, (x1, ly), (x1 + tw + 10, ly + th + 8), color, -1)
                        cv2.putText(annotated_frame, lbl_text, (x1 + 5, ly + th + 3), font, scale, (255, 255, 255), 1, cv2.LINE_AA)

                    out_writer.write(annotated_frame)

                    if frame_count % 5 == 0 or frame_count == total_frames:
                        pct = min(1.0, frame_count / float(total_frames))
                        progress_bar.progress(pct)
                        status_box.text(f"Processing frame {frame_count}/{total_frames} ({pct*100:.1f}%)...")

                cap.release()
                out_writer.release()
                elapsed_t = time.time() - start_t
                proc_fps = round(frame_count / max(0.1, elapsed_t), 1)

                status_box.success(f"✅ Video processing complete! ({elapsed_t:.1f}s, {proc_fps} FPS)")

                # Re-encode video to H.264 so HTML5 browser video element plays it natively
                browser_video_path = convert_to_h264(raw_out_path, final_out_path)

                overall_avg_conf = round(float(np.mean(conf_list)) * 100, 1) if conf_list else 0.0

                # Filter valid persistent tracks (seen for at least min_track_frames) to ignore short noise
                valid_people_ids = {
                    obj_id for obj_id in tracker.all_seen_ids
                    if tracker.frame_counts.get(obj_id, 0) >= tracker.min_track_frames
                }
                if not valid_people_ids and tracker.all_seen_ids:
                    valid_people_ids = tracker.all_seen_ids

                for obj_id in valid_people_ids:
                    if obj_id not in tracker.final_status:
                        if tracker.no_mask_consec.get(obj_id, 0) >= tracker.mask_consec.get(obj_id, 0):
                            tracker.final_status[obj_id] = "NO MASK"
                        else:
                            tracker.final_status[obj_id] = "MASK"

                unique_people = len(valid_people_ids)
                unique_no_mask = sum(1 for obj_id in valid_people_ids if tracker.final_status.get(obj_id) == "NO MASK")
                unique_mask = sum(1 for obj_id in valid_people_ids if tracker.final_status.get(obj_id) == "MASK")

                st.markdown("---")
                st.subheader("📊 Video Detection Metrics (Face Tracked)")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("👤 Unique People Detected", unique_people)
                m2.metric("😷 Wearing Mask (Unique)", unique_mask)
                m3.metric("❌ No Mask Violations (Unique)", unique_no_mask)
                m4.metric("🎯 Average Confidence", f"{overall_avg_conf}%" if overall_avg_conf > 0 else "N/A")

                st.caption(f"ℹ️ Frame-by-frame aggregate detections: {total_detections_sum} total detections across {frame_count} frames ({no_mask_detections_sum} no-mask, {mask_detections_sum} mask).")

                st.markdown("---")
                st.subheader("🎬 Processed Video Output")
                if os.path.exists(browser_video_path):
                    with open(browser_video_path, "rb") as vf:
                        video_bytes = vf.read()
                    st.video(video_bytes, format="video/mp4")

                timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                run_data = {
                    "timestamp": timestamp_str,
                    "mode": "Video File",
                    "total_faces": unique_people,
                    "mask_count": unique_mask,
                    "no_mask_count": unique_no_mask,
                    "avg_confidence": overall_avg_conf
                }
                st.session_state["latest_prediction"] = run_data
                st.session_state["detection_history"].insert(0, run_data)

        except Exception as e:
            st.error(f"Error processing video: {str(e)}")
        finally:
            for p in [in_path, raw_out_path, final_out_path]:
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass


# ─── 13. PAGE 5: 📊 ANALYTICS ─────────────────────────────────────────────────
elif nav_choice == "📊 Analytics":
    st.subheader("📊 Session Analytics & Detection Logs")

    history = st.session_state["detection_history"]

    if not history:
        st.info("No detection data available")
    else:
        df = pd.DataFrame(history)

        total_runs = len(df)
        sum_faces = df["total_faces"].sum()
        sum_mask = df["mask_count"].sum()
        sum_no_mask = df["no_mask_count"].sum()
        valid_confs = df[df["avg_confidence"] > 0]["avg_confidence"]
        overall_avg_conf = round(float(valid_confs.mean()), 1) if not valid_confs.empty else 0.0
        mask_pct = round((sum_mask / sum_faces * 100), 1) if sum_faces > 0 else 0.0

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Runs", total_runs)
        c2.metric("Total Face Detections", sum_faces)
        c3.metric("Mask Detections", sum_mask)
        c4.metric("No-Mask Detections", sum_no_mask)
        c5.metric("Mask Compliance %", f"{mask_pct}%")

        st.markdown("---")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.write("**Mask vs. No Mask Detections**")
            chart_data = pd.DataFrame({
                "Category": ["Wearing Mask", "Without Mask"],
                "Count": [sum_mask, sum_no_mask]
            }).set_index("Category")
            st.bar_chart(chart_data)

        with chart_col2:
            st.write("**Confidence Distribution across Runs**")
            if not valid_confs.empty:
                st.line_chart(df["avg_confidence"])
            else:
                st.caption("No confidence scores logged yet.")

        st.markdown("---")
        st.write("**Detailed History Logs**")
        st.dataframe(df, use_container_width=True)

        if st.button("🗑️ Clear History"):
            st.session_state["detection_history"] = []
            st.session_state["latest_prediction"] = None
            st.rerun()


# ─── 14. PAGE 6: ℹ️ MODEL INFO ─────────────────────────────────────────────────
elif nav_choice == "ℹ️ Model Info":
    st.subheader("ℹ️ Model Architecture & Specifications")

    st.markdown("""
    <div class="glass-card">
        <h3>Model Specifications</h3>
        <ul>
            <li><b>Classifier Architecture:</b> MobileNetV2 Fine-Tuned (ImageNet pretrained base frozen, custom dense top head)</li>
            <li><b>Face Detector:</b> OpenCV DNN ResNet-10 Caffe SSD (Single Shot Detector)</li>
            <li><b>Input Dimensions:</b> 224 × 224 × 3 (Classifier ROI), 300 × 300 (Face Detector Blob)</li>
            <li><b>Classes:</b> 2 classes (<code>with_mask</code>, <code>without_mask</code>)</li>
            <li><b>Preprocessing:</b> <code>tf.keras.applications.mobilenet_v2.preprocess_input</code> (normalizes inputs to [-1, 1])</li>
            <li><b>Frameworks:</b> TensorFlow / Keras & OpenCV DNN</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("🎯 Evaluation & Performance Metrics")

    # Check if evaluation plot exists
    plot_path = "models/training_plot.png"
    if os.path.exists(plot_path):
        st.write("**Trained Model Accuracy & Loss Curves**")
        st.image(plot_path, caption="MobileNetV2 Fine-Tuning Training History", use_container_width=True)

    # Required metric check or fallback notice
    st.markdown("""
    ```text
    Evaluation metrics not available.
    Run model evaluation to calculate Accuracy, Precision, Recall and F1 Score.
    ```
    """)

    if st.button("🧪 Run Model Evaluation on Local Dataset"):
        dataset_dir = "dataset"
        if not os.path.exists(dataset_dir):
            st.error("Dataset directory 'dataset/' not found on disk.")
        elif mask_net is None:
            st.error("Mask classifier model is not loaded.")
        else:
            with st.spinner("Evaluating model on dataset/ images..."):
                y_true = []
                y_pred = []
                classes = ["with_mask", "without_mask"]
                exts = {".jpg", ".jpeg", ".png", ".bmp"}

                for idx, cls in enumerate(classes):
                    cls_folder = os.path.join(dataset_dir, cls)
                    if not os.path.exists(cls_folder):
                        continue
                    files = [f for f in os.listdir(cls_folder) if os.path.splitext(f)[1].lower() in exts][:100]

                    for fname in files:
                        fpath = os.path.join(cls_folder, fname)
                        try:
                            img = cv2.imread(fpath)
                            if img is None:
                                continue
                            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            img_resized = cv2.resize(img_rgb, IMG_SIZE)
                            arr = img_to_array(img_resized).astype("float32")
                            arr = preprocess_input(arr)
                            pred = mask_net.predict(np.expand_dims(arr, 0), verbose=0)[0]
                            pred_idx = 0 if pred[0] > pred[1] else 1

                            y_true.append(idx)
                            y_pred.append(pred_idx)
                        except Exception:
                            pass

                if len(y_true) > 0:
                    acc = accuracy_score(y_true, y_pred)
                    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted")

                    st.success("✅ Model Evaluation Complete!")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Accuracy", f"{acc * 100:.2f}%")
                    m2.metric("Precision", f"{prec * 100:.2f}%")
                    m3.metric("Recall", f"{rec * 100:.2f}%")
                    m4.metric("F1 Score", f"{f1 * 100:.2f}%")
                else:
                    st.warning("No valid images found in dataset/ for evaluation.")


# ─── 15. PAGE 7: ℹ️ ABOUT ───────────────────────────────────────────────────────
elif nav_choice == "ℹ️ About":
    st.subheader("ℹ️ About MaskVision AI")

    st.markdown("""
    ### **MaskVision AI**
    > An AI-powered computer vision system for detecting whether people are wearing face masks using the existing trained face-mask detection model.

    #### **Technology Stack**
    - **Python**: Core programming language
    - **OpenCV**: Computer vision, face detection (Caffe SSD), bounding box rendering
    - **TensorFlow / Keras**: MobileNetV2 deep neural network model inference
    - **Streamlit**: Modern interactive web application UI framework
    - **NumPy & Pandas**: Array processing, data handling, and session logging
    - **Pillow & Matplotlib**: Image manipulation and visualization curves
    """)
