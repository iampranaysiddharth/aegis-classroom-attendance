import os
import cv2
import json
import time
import urllib.request
from pathlib import Path
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog

import numpy as np
import pandas as pd


def make_json_safe(obj):
    """Convert NumPy/OpenCV values into normal Python values before json.dump."""
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# =========================================================
# AEGIS MULTI-VIEW CLASSROOM ATTENDANCE - NO INSIGHTFACE
# Uses OpenCV YuNet for face detection + OpenCV SFace for recognition
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATASET_DIR = BASE_DIR / "dataset_sface"
PROOF_DIR = BASE_DIR / "attendance_proofs"
UNKNOWN_DIR = BASE_DIR / "unknown_faces"

EMBEDDING_FILE = BASE_DIR / "student_embeddings.json"
ATTENDANCE_FILE = BASE_DIR / "attendance.csv"

YUNET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

# Enrollment settings
TARGET_SAMPLES = 20
CAPTURE_INTERVAL = 0.30
MIN_FACE_WIDTH = 70
MIN_BLUR = 55.0
MIN_BRIGHTNESS = 35.0
DUPLICATE_EMBED_SIM = 0.96

# Recognition settings
# OpenCV SFace cosine scores: higher = more similar. 0.363 is common minimum; 0.45 is safer.
MATCH_THRESHOLD = 0.45
STRONG_MATCH_THRESHOLD = 0.55
MIN_DET_SCORE = 0.75

MODELS_DIR.mkdir(exist_ok=True)
DATASET_DIR.mkdir(exist_ok=True)
PROOF_DIR.mkdir(exist_ok=True)
UNKNOWN_DIR.mkdir(exist_ok=True)


def sanitize_name(name: str) -> str:
    return "_".join(name.strip().split())


def download_if_missing(path: Path, url: str):
    if path.exists() and path.stat().st_size > 100000:
        return
    print(f"Downloading {path.name}...")
    urllib.request.urlretrieve(url, str(path))


def ensure_models():
    download_if_missing(YUNET_MODEL, YUNET_URL)
    download_if_missing(SFACE_MODEL, SFACE_URL)


def has_required_opencv_apis():
    return hasattr(cv2, "FaceDetectorYN_create") and hasattr(cv2, "FaceRecognizerSF_create")


class FaceEngine:
    def __init__(self):
        ensure_models()
        if not has_required_opencv_apis():
            raise RuntimeError(
                "Your OpenCV version does not support FaceDetectorYN/FaceRecognizerSF. "
                "Install/upgrade using: pip install --upgrade opencv-contrib-python"
            )
        self.detector = cv2.FaceDetectorYN_create(str(YUNET_MODEL), "", (320, 320), 0.75, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF_create(str(SFACE_MODEL), "")

    def detect(self, image_bgr, score_threshold=MIN_DET_SCORE):
        h, w = image_bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(image_bgr)
        if faces is None:
            return []
        result = []
        for f in faces:
            x, y, bw, bh = f[:4].astype(int)
            score = float(f[-1])
            if score < score_threshold:
                continue
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w, x + bw), min(h, y + bh)
            if x2 <= x1 or y2 <= y1:
                continue
            result.append({"raw": f, "box": (x1, y1, x2, y2), "score": score})
        return result

    def align_crop(self, image_bgr, face_raw):
        return self.recognizer.alignCrop(image_bgr, face_raw)

    def feature(self, aligned_face_bgr):
        feat = self.recognizer.feature(aligned_face_bgr)
        feat = np.array(feat, dtype=np.float32).flatten()
        norm = np.linalg.norm(feat)
        if norm > 0:
            feat = feat / norm
        return feat

    def match_score(self, feat1, feat2):
        f1 = np.array(feat1, dtype=np.float32).reshape(1, -1)
        f2 = np.array(feat2, dtype=np.float32).reshape(1, -1)
        return float(self.recognizer.match(f1, f2, cv2.FaceRecognizerSF_FR_COSINE))


def blur_score(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def brightness_score(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def enhance_face(face_bgr):
    # Simple enhancement for small/classroom crops before saving/review.
    face = cv2.resize(face_bgr, (112, 112))
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    merged = cv2.merge((l2, a, b))
    face = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(face, -1, kernel)


def load_db():
    if not EMBEDDING_FILE.exists():
        return {}
    with open(EMBEDDING_FILE, "r") as f:
        data = json.load(f)
    return data


def save_db(db):
    with open(EMBEDDING_FILE, "w") as f:
        json.dump(db, f, indent=2)


def average_embedding(embeddings):
    arr = np.array(embeddings, dtype=np.float32)
    avg = np.mean(arr, axis=0)
    norm = np.linalg.norm(avg)
    if norm > 0:
        avg = avg / norm
    return avg.astype(float).tolist()


def mark_attendance_once_per_day(name, mode="classroom_photo", confidence=0.0):
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    if ATTENDANCE_FILE.exists():
        df = pd.read_csv(ATTENDANCE_FILE)
    else:
        df = pd.DataFrame(columns=["name", "date", "time", "mode", "confidence"])

    for col in ["name", "date", "time", "mode", "confidence"]:
        if col not in df.columns:
            df[col] = ""

    if ((df["name"] == name) & (df["date"] == date_str)).any():
        return False

    df.loc[len(df)] = [name, date_str, time_str, mode, round(float(confidence), 4)]
    df.to_csv(ATTENDANCE_FILE, index=False)
    return True


def enroll_student(engine: FaceEngine, name: str, status_callback=None):
    name = sanitize_name(name)
    if not name:
        return False, "Name cannot be empty."

    student_dir = DATASET_DIR / name
    student_dir.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return False, "Webcam not accessible."

    embeddings = []
    last_capture = 0.0
    status = "Look at camera"
    pose_tips = [
        "Look straight", "Turn slightly left", "Turn slightly right",
        "Move a little back", "Move a little closer", "Normal face",
        "Slight smile", "Look straight again"
    ]

    try:
        while len(embeddings) < TARGET_SAMPLES:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            display = frame.copy()
            faces = engine.detect(frame, score_threshold=0.75)

            if faces:
                # biggest face
                face = max(faces, key=lambda d: (d["box"][2]-d["box"][0]) * (d["box"][3]-d["box"][1]))
                x1, y1, x2, y2 = face["box"]
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 2)
                crop = frame[y1:y2, x1:x2]
                width = x2 - x1

                if width < MIN_FACE_WIDTH:
                    status = "Move closer"
                elif blur_score(crop) < MIN_BLUR:
                    status = "Image blurry - hold still"
                elif brightness_score(crop) < MIN_BRIGHTNESS:
                    status = "Low light - improve lighting"
                elif time.time() - last_capture >= CAPTURE_INTERVAL:
                    aligned = engine.align_crop(frame, face["raw"])
                    aligned = enhance_face(aligned)
                    feat = engine.feature(aligned)

                    too_similar = False
                    if embeddings:
                        sims = [float(np.dot(np.array(feat), np.array(e))) for e in embeddings[-5:]]
                        too_similar = max(sims) > DUPLICATE_EMBED_SIM

                    if too_similar:
                        status = "Change angle slightly"
                    else:
                        idx = len(embeddings)
                        img_path = student_dir / f"{name}_{idx:03d}.jpg"
                        cv2.imwrite(str(img_path), aligned)
                        embeddings.append(feat.tolist())
                        last_capture = time.time()
                        status = f"Captured {len(embeddings)}/{TARGET_SAMPLES}"
                        if status_callback:
                            status_callback(status)
            else:
                status = "Face not detected"

            tip = pose_tips[min(len(embeddings) // 3, len(pose_tips)-1)]
            lines = [
                "AEGIS ENROLLMENT",
                f"Student: {name}",
                f"Samples: {len(embeddings)}/{TARGET_SAMPLES}",
                f"Instruction: {tip}",
                f"Status: {status}",
                "Press Q to cancel"
            ]
            y = 28
            for line in lines:
                cv2.putText(display, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255,255,255), 2)
                y += 30
            cv2.imshow("Enrollment", display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                return False, "Enrollment cancelled."

        if len(embeddings) < 5:
            return False, "Not enough good samples captured."

        db = load_db()
        db[name] = {
            "name": name,
            "samples": len(embeddings),
            "embedding": average_embedding(embeddings),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        save_db(db)
        return True, f"{name} enrolled with {len(embeddings)} samples."
    finally:
        cap.release()
        cv2.destroyAllWindows()


def recognize_feature(engine: FaceEngine, feat, db):
    best_name = "Unknown"
    best_score = -1.0
    for name, rec in db.items():
        score = engine.match_score(feat, rec["embedding"])
        if score > best_score:
            best_name = name
            best_score = score
    if best_score >= MATCH_THRESHOLD:
        return best_name, best_score
    return "Unknown", best_score


def process_classroom_images(engine: FaceEngine, image_paths, status_callback=None):
    db = load_db()
    if not db:
        return False, "No enrolled students found. Enroll students first."

    now_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_unknown_dir = UNKNOWN_DIR / now_tag
    session_unknown_dir.mkdir(parents=True, exist_ok=True)

    recognized = {}  # name -> best score
    all_detections = []
    unknown_count = 0

    for img_index, path in enumerate(image_paths, start=1):
        image = cv2.imread(str(path))
        if image is None:
            continue
        annotated = image.copy()
        faces = engine.detect(image, score_threshold=0.70)
        if status_callback:
            status_callback(f"Processing image {img_index}: {len(faces)} faces detected")

        for face_index, face in enumerate(faces, start=1):
            x1, y1, x2, y2 = face["box"]
            crop = image[y1:y2, x1:x2]

            try:
                aligned = engine.align_crop(image, face["raw"])
                aligned = enhance_face(aligned)
                feat = engine.feature(aligned)
                name, score = recognize_feature(engine, feat, db)
            except Exception:
                name, score = "Unknown", -1.0
                aligned = enhance_face(crop) if crop.size else crop

            if name != "Unknown":
                prev = recognized.get(name, -1.0)
                if score > prev:
                    recognized[name] = score
                label = f"{name} {score:.2f}"
                color = (0, 255, 0) if score >= STRONG_MATCH_THRESHOLD else (0, 200, 255)
            else:
                unknown_count += 1
                label = f"Unknown {score:.2f}"
                color = (0, 0, 255)
                if aligned is not None and aligned.size:
                    cv2.imwrite(str(session_unknown_dir / f"unknown_img{img_index}_face{face_index}.jpg"), aligned)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, label, (x1, max(20, y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
            all_detections.append({"image": str(path), "name": name, "score": round(score, 4), "box": [int(x1), int(y1), int(x2), int(y2)]})

        proof_path = PROOF_DIR / f"proof_{now_tag}_img{img_index}.jpg"
        cv2.imwrite(str(proof_path), annotated)

    # mark attendance only once per student after fusion
    newly_marked = []
    already_marked = []
    for name, score in recognized.items():
        if mark_attendance_once_per_day(name, mode="multi_view_classroom", confidence=score):
            newly_marked.append(name)
        else:
            already_marked.append(name)

    enrolled = set(db.keys())
    present = set(recognized.keys())
    absent = sorted(enrolled - present)

    summary = {
        "present": sorted(present),
        "newly_marked": sorted(newly_marked),
        "already_marked": sorted(already_marked),
        "absent": absent,
        "unknown_faces": unknown_count,
        "recognized_scores": {k: round(v, 4) for k, v in sorted(recognized.items())},
        "proof_folder": str(PROOF_DIR),
        "unknown_folder": str(session_unknown_dir),
        "detections": all_detections
    }

    with open(PROOF_DIR / f"summary_{now_tag}.json", "w") as f:
        json.dump(make_json_safe(summary), f, indent=2)

    msg = (
        f"Attendance complete. Present: {len(present)} | Absent: {len(absent)} | "
        f"Unknown faces: {unknown_count}\n\n"
        f"Present: {', '.join(sorted(present)) if present else 'None'}\n"
        f"Absent: {', '.join(absent) if absent else 'None'}\n\n"
        f"Proof images saved in: {PROOF_DIR}"
    )
    return True, msg


class AegisApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Aegis Multi-View Classroom Attendance")
        self.root.geometry("980x620")
        self.root.configure(bg="#050816")
        self.status = tk.StringVar(value="Loading face engine...")
        self.sub = tk.StringVar(value="OpenCV YuNet + SFace, no InsightFace required")

        self.engine = None
        self.build_ui()
        self.root.after(300, self.load_engine)

    def build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#050816")
        style.configure("Card.TFrame", background="#0e1730")
        style.configure("Title.TLabel", background="#050816", foreground="#7df9ff", font=("Segoe UI", 26, "bold"))
        style.configure("Sub.TLabel", background="#050816", foreground="#a9b8ff", font=("Segoe UI", 12))
        style.configure("CardTitle.TLabel", background="#0e1730", foreground="white", font=("Segoe UI", 18, "bold"))
        style.configure("CardText.TLabel", background="#0e1730", foreground="#c9d4ff", font=("Segoe UI", 11))
        style.configure("Neon.TButton", font=("Segoe UI", 13, "bold"), padding=14)

        outer = ttk.Frame(self.root)
        outer.pack(fill="both", expand=True, padx=24, pady=22)
        ttk.Label(outer, text="AEGIS CLASSROOM ATTENDANCE", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, text="Rapid multi-view attendance from classroom photos", style="Sub.TLabel").pack(anchor="w", pady=(4,18))

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body, style="Card.TFrame")
        right = ttk.Frame(body, style="Card.TFrame")
        left.pack(side="left", fill="both", expand=True, padx=(0,12))
        right.pack(side="right", fill="both", expand=True)

        ttk.Label(left, text="Control Panel", style="CardTitle.TLabel").pack(anchor="w", padx=24, pady=(24,10))
        ttk.Label(left, text="Enroll each student once. Then select one to three classroom photos and the system fuses recognition results into attendance.", style="CardText.TLabel", wraplength=390).pack(anchor="w", padx=24, pady=(0,18))

        ttk.Button(left, text="Enroll Student", style="Neon.TButton", command=self.enroll).pack(fill="x", padx=24, pady=8)
        ttk.Button(left, text="Start Classroom Photo Attendance", style="Neon.TButton", command=self.classroom_attendance).pack(fill="x", padx=24, pady=8)
        ttk.Button(left, text="Open Proof Folder", style="Neon.TButton", command=lambda: os.startfile(PROOF_DIR)).pack(fill="x", padx=24, pady=8)
        ttk.Button(left, text="Exit", style="Neon.TButton", command=self.root.destroy).pack(fill="x", padx=24, pady=8)

        box = tk.Frame(left, bg="#071126", highlightbackground="#1b3d84", highlightthickness=1)
        box.pack(fill="x", padx=24, pady=24)
        tk.Label(box, textvariable=self.status, bg="#071126", fg="#7df9ff", font=("Segoe UI", 15, "bold"), wraplength=390, justify="left").pack(anchor="w", padx=16, pady=(14,4))
        tk.Label(box, textvariable=self.sub, bg="#071126", fg="#bfd1ff", font=("Segoe UI", 11), wraplength=390, justify="left").pack(anchor="w", padx=16, pady=(0,14))

        ttk.Label(right, text="Novel Workflow", style="CardTitle.TLabel").pack(anchor="w", padx=24, pady=(24,10))
        text = (
            "1. One-time registration\n"
            "   The webcam captures 20 varied face samples per student.\n\n"
            "2. Multi-view classroom capture\n"
            "   Teacher selects one to three class photos.\n\n"
            "3. Auto localization and zoom\n"
            "   Every face is detected, aligned, enhanced, and converted into a face embedding.\n\n"
            "4. Identity fusion\n"
            "   Repeated matches across photos are merged into one final attendance result.\n\n"
            "5. Proof and review\n"
            "   Annotated images and unknown face crops are saved automatically."
        )
        ttk.Label(right, text=text, style="CardText.TLabel", wraplength=430, justify="left").pack(anchor="w", padx=24, pady=(0,20))

    def set_status(self, main, sub=""):
        self.status.set(main)
        self.sub.set(sub)
        self.root.update_idletasks()

    def load_engine(self):
        try:
            self.engine = FaceEngine()
            self.set_status("System ready", "Enroll students or start classroom photo attendance.")
        except Exception as e:
            self.set_status("Face engine failed to load", str(e))
            messagebox.showerror("Engine Error", str(e))

    def enroll(self):
        if self.engine is None:
            messagebox.showwarning("Wait", "Face engine is not loaded yet.")
            return
        name = simpledialog.askstring("Enroll Student", "Enter student name:", parent=self.root)
        if not name:
            return
        self.set_status("Enrollment started", "Follow the on-screen pose instructions.")
        ok, msg = enroll_student(self.engine, name, lambda m: self.set_status("Enrollment running", m))
        if ok:
            self.set_status(msg, "Student embedding database updated.")
            messagebox.showinfo("Success", msg)
        else:
            self.set_status(msg, "Enrollment failed or cancelled.")
            messagebox.showwarning("Enrollment", msg)

    def classroom_attendance(self):
        if self.engine is None:
            messagebox.showwarning("Wait", "Face engine is not loaded yet.")
            return
        paths = filedialog.askopenfilenames(
            title="Select 1 to 3 classroom photos",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not paths:
            return
        if len(paths) > 3:
            messagebox.showwarning("Limit", "Select maximum 3 images for fast classroom attendance.")
            paths = paths[:3]
        self.set_status("Processing classroom photos", "Detecting and recognizing faces...")
        ok, msg = process_classroom_images(self.engine, paths, lambda m: self.set_status("Processing", m))
        if ok:
            self.set_status("Attendance completed", msg)
            messagebox.showinfo("Attendance Summary", msg)
        else:
            self.set_status("Attendance failed", msg)
            messagebox.showwarning("Attendance", msg)


def main():
    root = tk.Tk()
    app = AegisApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
