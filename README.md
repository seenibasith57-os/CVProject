# 🛡️ MaskVision AI — Intelligent Face Mask Detection System

**MaskVision AI** is a state-of-the-art computer vision and deep learning system designed for real-time automated face mask compliance detection. It leverages transfer learning with **MobileNetV2** for high-accuracy mask classification and **OpenCV Caffe SSD** with multi-scale aspect-ratio validation for robust face detection.

Includes command-line tools for image/video auditing and a modern, dark-themed **Streamlit** web application dashboard.

---

## 🌟 Key Features

- **Multi-Scale Face Detection**: Enhanced OpenCV Caffe SSD face detector with multi-resolution scaling ($300 \times 300$ and $600 \times 600$) and Non-Maximum Suppression (NMS) to capture small faces, edge subjects, and faces with masks/glasses.
- **Aspect-Ratio & Geometry Validation**: Rejects non-face artifacts (e.g. folds on blue jeans, clothing patterns, or background banners) by validating face bounding box proportions ($0.55 \le \text{width}/\text{height} \le 1.35$).
- **Color Space Preprocessing**: Native BGR-to-RGB preprocessing pipeline ensuring MobileNetV2 receives color channels matching training distributions.
- **Centroid Face Tracking**: Object tracking (`CentroidTracker`) for video streams with persistent frame filtering to count unique individuals accurately without duplicate counts.
- **Modern Dark Web App**: Built with Streamlit, featuring custom CSS glassmorphism cards, metric status pills, interactive charts, and live camera support.

---

## 📁 Project Structure

```text
face_mask_detection/
│
├── dataset/                        ← Training images (downloaded/prepared)
│   ├── with_mask/                  ← Face images WITH mask
│   └── without_mask/               ← Face images WITHOUT mask
│
├── face_detector/                  ← OpenCV Caffe SSD Face Detector
│   ├── deploy.prototxt             ← Caffe model configuration
│   └── res10_300x300_ssd_iter_140000.caffemodel ← Model weights
│
├── models/                         ← Trained Classifier Artifacts
│   ├── mask_detector.h5 / .keras   ← MobileNetV2 trained weights
│   └── training_plot.png           ← Accuracy & loss curves plot
│
├── screenshots/                    ← Auto-saved violation snapshots
├── templates/ & static/            ← Web assets for Flask/HTML options
│
├── train_mask_detector.py          ← Step 1: Model training script
├── detect_image.py                 ← Step 2a: CLI single image detection
├── detect_mask_video.py            ← Step 2b: CLI video/webcam stream detection
├── app.py                          ← Step 2c: Streamlit Web Dashboard
├── requirements.txt                ← Dependency manifest
└── README.md                       ← Project documentation
```

---

## ⚙️ Installation & Setup

### 1. Clone Repository & Environment Setup

```bash
git clone https://github.com/your-username/face-mask-detection.git
cd face-mask-detection

# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS / Linux
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🏋️ Step 1 — Train the Model (Optional)

If you already have `models/mask_detector.h5`, you can skip directly to detection. To train from scratch:

1. Prepare your dataset in `dataset/`:
   ```text
   dataset/
   ├── with_mask/       ← ~1,000+ images of people wearing masks
   └── without_mask/    ← ~1,000+ images of unmasked faces
   ```

2. Run training:
   ```bash
   python train_mask_detector.py
   ```

   **Training Hyperparameters:**
   | Parameter | Default | Description |
   |-----------|---------|-------------|
   | `IMG_SIZE` | `(224, 224)` | Input resolution for MobileNetV2 |
   | `BATCH_SIZE` | `32` | Training batch size |
   | `EPOCHS` | `20` | Max training epochs (Early stopping applied) |
   | `LEARNING_RATE` | `1e-4` | Adam optimizer learning rate |

---

## 🚀 Step 2 — Run Mask Detection

### 🖥️ Option A: Streamlit Web Dashboard (Recommended)

Launch the interactive web application:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser to access:
- **🏠 Dashboard**: System overview & session summary metrics.
- **📷 Image Detection**: Upload JPG/PNG images for multi-face detection, bounding box overlays, and face crop breakdowns.
- **📹 Live Camera**: Live webcam feed or browser camera snapshots.
- **🎥 Video Detection**: Process MP4/AVI/MOV videos frame-by-frame with H.264 browser playback & tracked metrics.
- **📊 Analytics**: View detection history, compliance percentages, and interactive charts.
- **ℹ️ Model Info**: Model architecture specifications & local dataset evaluation.

---

### 🎥 Option B: CLI Real-Time Video / Webcam Detection

```bash
# Run on default webcam
python detect_mask_video.py

# Run on a video file
python detect_mask_video.py --source video.mp4

# Run with verbose prediction output
python detect_mask_video.py --debug
```

**Controls:**
- Press `Q` to exit video stream.
- Press `S` to save a manual screenshot.

---

### 🖼️ Option C: CLI Single Image Detection

```bash
# View detection output on an image
python detect_image.py --image photo.jpg

# Save annotated output automatically
python detect_image.py --image photo.jpg --save

# Save screenshot only if a mask violation is detected
python detect_image.py --image photo.jpg --screenshot
```

---

## 🏗️ Technical Architecture

```text
Input Frame / Image
        │
        ▼
Multi-Scale Face Detector (OpenCV DNN Caffe SSD)
   ├─ Resolution Passes: (300×300) & (600×600)
   ├─ Aspect-Ratio Filter: 0.55 <= (w / h) <= 1.35
   └─ Non-Maximum Suppression (NMS)
        │
        ▼
BGR -> RGB Preprocessing & 10% Bounding Box Expansion
        │
        ▼
MobileNetV2 Classifier (Transfer Learning)
   ├─ AveragePooling2D (7×7) -> Flatten
   ├─ Dense(128, ReLU) -> Dropout(0.5)
   └─ Dense(2, Softmax) → [with_mask, without_mask]
        │
        ▼
Centroid Tracking & Metric Aggregation
```

---

## 📋 Dependencies

- `tensorflow` / `keras`: Deep learning model loading & inference
- `opencv-python` / `opencv-contrib-python`: Image & video processing, OpenCV DNN
- `streamlit`: Web dashboard framework
- `numpy` & `pandas`: Data manipulation and detection history
- `scikit-learn`: Model evaluation metrics
- `pillow` & `matplotlib`: Image handling & training visualization

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.