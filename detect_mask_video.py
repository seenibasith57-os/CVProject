"""
Face Mask Detection - Fixed Detection Script
- Prints raw prediction scores so you can see exactly what model outputs
- Correct class index mapping
- Higher confidence threshold to avoid misclassification
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
import os
import time
from datetime import datetime
import argparse

# ─── Config ───────────────────────────────────────────────────────────────────
IMG_SIZE         = (224, 224)
CONF_THRESHOLD   = 0.50    # face detector minimum confidence
MASK_THRESHOLD   = 0.70    # mask classifier — must be 70%+ sure
MODEL_PATH       = "models/mask_detector.h5"
FACE_PROTO       = "face_detector/deploy.prototxt"
FACE_WEIGHTS     = "face_detector/res10_300x300_ssd_iter_140000.caffemodel"
SCREENSHOTS_DIR  = "screenshots"

COLOR_MASK       = (0, 200, 80)
COLOR_NO_MASK    = (0, 60, 220)
COLOR_HUD        = (255, 255, 255)

os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

# ─── Load models ──────────────────────────────────────────────────────────────
def load_models():
    if not os.path.exists(FACE_PROTO) or not os.path.exists(FACE_WEIGHTS):
        print("[ERROR] Face detector files missing in face_detector/ folder.")
        exit(1)
    face_net = cv2.dnn.readNet(FACE_PROTO, FACE_WEIGHTS)
    print("[INFO]  Face detector loaded.")

    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Mask model not found at {MODEL_PATH}")
        print("        Run  py train_mask_detector.py  first.")
        exit(1)
    mask_net = load_model(MODEL_PATH)
    print("[INFO]  Mask classifier loaded.")

    # ── Print class mapping so we know which index = which class ─────────────
    # ImageDataGenerator.flow_from_directory sorts classes alphabetically:
    # with_mask = index 0,  without_mask = index 1
    print("[INFO]  Class mapping (alphabetical):")
    print("          index 0 → with_mask    (Mask ✅)")
    print("          index 1 → without_mask (No Mask ❌)\n")

    return face_net, mask_net

# ─── Detect faces ─────────────────────────────────────────────────────────────
def detect_faces(frame, face_net):
    h, w = frame.shape[:2]
    boxes, confidences = [], []
    scales = [(300, 300)]
    if max(h, w) > 500:
        scales.append((600, 600))
    eff_thr = max(0.45, CONF_THRESHOLD)
    for sw, sh in scales:
        blob = cv2.dnn.blobFromImage(frame, 1.0, (sw, sh), (104.0, 177.0, 123.0))
        face_net.setInput(blob)
        dets = face_net.forward()
        for i in range(dets.shape[2]):
            conf = float(dets[0, 0, i, 2])
            if conf < eff_thr:
                continue
            box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 20 or bh < 20:
                continue
            aspect_ratio = bw / float(bh)
            if aspect_ratio < 0.55 or aspect_ratio > 1.35:
                continue
            boxes.append([x1, y1, bw, bh])
            confidences.append(conf)
    if not boxes:
        return []
    indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=eff_thr, nms_threshold=0.3)
    final_rects = []
    if len(indices) > 0:
        for idx in indices.flatten():
            bx, by, bw, bh = boxes[idx]
            final_rects.append((bx, by, bx + bw, by + bh))
    return final_rects

# ─── Classify face ────────────────────────────────────────────────────────────
def classify_face(face_crop, mask_net, debug=False):
    """
    Returns (label, confidence).
    Class indices (alphabetical from ImageDataGenerator):
      0 = with_mask    → label "Mask"
      1 = without_mask → label "No Mask"
    """
    face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face_rgb, IMG_SIZE)
    face = img_to_array(face)
    face = preprocess_input(face)
    face = np.expand_dims(face, axis=0)

    preds = mask_net.predict(face, verbose=0)[0]

    # preds[0] = probability of with_mask
    # preds[1] = probability of without_mask
    with_mask_prob    = float(preds[0])
    without_mask_prob = float(preds[1])

    if debug:
        print(f"  with_mask={with_mask_prob:.3f}  "
              f"without_mask={without_mask_prob:.3f}")

    # Only classify if model is confident enough
    max_prob = max(with_mask_prob, without_mask_prob)
    if max_prob < MASK_THRESHOLD:
        return None, max_prob   # not confident — skip

    if with_mask_prob > without_mask_prob:
        return "Mask", with_mask_prob
    else:
        return "No Mask", without_mask_prob

# ─── Centroid Face Tracker ───────────────────────────────────────────────────
class CentroidTracker:
    def __init__(self, max_disappeared=30, max_distance=150):
        self.next_object_id = 1
        self.objects = {}         # obj_id -> (cX, cY)
        self.bboxes = {}          # obj_id -> (x1, y1, x2, y2)
        self.disappeared = {}     # obj_id -> frame count
        self.no_mask_consec = {}  # obj_id -> frame count
        self.violation_logged = {}# obj_id -> bool
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid, bbox):
        obj_id = self.next_object_id
        self.objects[obj_id] = centroid
        self.bboxes[obj_id] = bbox
        self.disappeared[obj_id] = 0
        self.no_mask_consec[obj_id] = 0
        self.violation_logged[obj_id] = False
        self.next_object_id += 1

    def deregister(self, obj_id):
        del self.objects[obj_id]
        del self.bboxes[obj_id]
        del self.disappeared[obj_id]
        if obj_id in self.no_mask_consec:
            del self.no_mask_consec[obj_id]
        if obj_id in self.violation_logged:
            del self.violation_logged[obj_id]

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

# ─── Draw box ─────────────────────────────────────────────────────────────────
def draw_annotation(frame, x1, y1, x2, y2, label, conf, obj_id=None):
    color = COLOR_MASK if label == "Mask" else COLOR_NO_MASK
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    id_str = f"P#{obj_id} | " if obj_id is not None else ""
    text = f"{id_str}{label}: {conf*100:.0f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.6, 1)
    ly = max(y1 - th - 10, 0)
    cv2.rectangle(frame, (x1, ly), (x1 + tw + 10, ly + th + 10), color, -1)
    cv2.putText(frame, text, (x1 + 5, ly + th + 5),
                font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

# ─── HUD ──────────────────────────────────────────────────────────────────────
def draw_hud(frame, total_tracked, with_mask, without_mask, fps):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "FACE MASK DETECTION (TRACKED)",
                (10, 25), font, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Faces Present: {total_tracked}",
                (10, 50), font, 0.65, COLOR_HUD, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Mask    : {with_mask}",
                (10, 72), font, 0.65, COLOR_MASK, 2, cv2.LINE_AA)
    cv2.putText(frame, f"No Mask : {without_mask}",
                (w // 2, 72), font, 0.65, COLOR_NO_MASK, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS {fps:.0f}",
                (w - 80, h - 15), font, 0.55, (140, 140, 140), 1, cv2.LINE_AA)

# ─── Screenshot ───────────────────────────────────────────────────────────────
def save_screenshot(frame, count, obj_id):
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(SCREENSHOTS_DIR, f"violation_{count}_person_{obj_id}_{ts}.jpg")
    cv2.imwrite(path, frame)
    print(f"[SAVED] {path}")

# ─── Main ─────────────────────────────────────────────────────────────────────
def run(source, save_violations=True, debug=False):
    face_net, mask_net = load_models()

    cap = cv2.VideoCapture(0 if source == "webcam" else source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {source}")
        exit(1)

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO]  Source: {source}  {fw}x{fh}")
    print("        Q=quit  S=screenshot  D=toggle debug\n")

    tracker = CentroidTracker(max_disappeared=30, max_distance=150)
    total_violations = 0
    fps_t  = time.time()
    fc     = 0
    fps    = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO]  Stream ended.")
            break

        faces = detect_faces(frame, face_net)
        active_objects = tracker.update(faces)

        with_mask_count    = 0
        without_mask_count = 0

        for obj_id, (x1, y1, x2, y2) in active_objects.items():
            face_crop   = frame[y1:y2, x1:x2]
            label, conf = classify_face(face_crop, mask_net, debug=debug)

            if label is None:
                tracker.no_mask_consec[obj_id] = 0
                continue

            draw_annotation(frame, x1, y1, x2, y2, label, conf, obj_id=obj_id)

            if label == "Mask":
                with_mask_count += 1
                tracker.no_mask_consec[obj_id] = 0
            else:
                without_mask_count += 1
                tracker.no_mask_consec[obj_id] = tracker.no_mask_consec.get(obj_id, 0) + 1

                if tracker.no_mask_consec[obj_id] >= 3 and not tracker.violation_logged.get(obj_id, False):
                    tracker.violation_logged[obj_id] = True
                    total_violations += 1
                    print(f"[VIOLATION] #{total_violations}  Person #{obj_id}  conf={conf*100:.0f}%")
                    if save_violations:
                        save_screenshot(frame.copy(), total_violations, obj_id)

        draw_hud(frame, len(active_objects), with_mask_count, without_mask_count, fps)

        fc += 1
        el  = time.time() - fps_t
        if el >= 1.0:
            fps = fc / el; fc = 0; fps_t = time.time()

        cv2.imshow("Face Mask Detection", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("s"):
            save_screenshot(frame.copy(), total_violations, 0)
        elif k == ord("d"):
            debug = not debug
            print(f"[INFO]  Debug mode: {'ON' if debug else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE]  Total unique violations (no mask): {total_violations}")

# ─── Entry ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source",  default="webcam")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--debug",   action="store_true",
                    help="Print raw prediction scores per face")
    args = ap.parse_args()
    run(source=args.source,
        save_violations=not args.no_save,
        debug=args.debug)

