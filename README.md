# Aegis — Multi-View Classroom Attendance

Aegis marks attendance for an entire classroom from just 1–3 photos instead of
one camera per student or manual roll call. A teacher takes a few photos of
the room, and the system detects every face, matches it against enrolled
students, and produces a present/absent list — with a full visual audit trail.

## Result

In a real test run on a class of **60 students**, using **3 classroom photos**:
- **56/60 students correctly identified (93%)**
- **0 false matches** — every miss was a detection gap (partial occlusion), not a misidentification

## How it works

**1. One-time enrollment**
Each student is enrolled via webcam, capturing 20 face samples with live
quality gates — samples are rejected if the face is too small, blurry
(Laplacian variance threshold), poorly lit, or too similar to a sample
already captured (cosine similarity check to avoid redundant near-duplicate
poses). The 20 samples are averaged into a single normalized embedding per
student.

**2. Multi-view classroom capture**
Instead of relying on one perfect group photo, the teacher takes 1–3 photos
of the room. This is the core idea: a student only needs to be clearly
visible in *one* of the photos to be marked present, which solves the
occlusion and angle problems that break single-photo attendance systems at
classroom scale.

**3. Detection and recognition**
- Face detection: OpenCV **YuNet** (ONNX)
- Face recognition: OpenCV **SFace** (ONNX)
- Lightweight, no InsightFace or heavyweight model dependencies — runs on CPU
- Each detected face is aligned, contrast-enhanced (CLAHE) and sharpened
  before its embedding is computed
- Matched against the enrolled student database via cosine similarity
  (threshold 0.45, "strong match" at 0.55)

**4. Identity fusion**
Recognition results across all submitted photos are merged per student,
keeping the highest-confidence match. Attendance is marked once per student
per day.

**5. Proof and review**
Every run saves annotated images (bounding boxes + confidence scores) and
crops of any unrecognized face into a review folder — so there's a full
audit trail instead of a black-box present/absent list.

## Tech stack
Python, OpenCV (YuNet + SFace), NumPy, Pandas, Tkinter (GUI)

## Notes
Model weights (YuNet/SFace ONNX files) auto-download on first run from the
OpenCV Zoo. Student photos, embeddings, and attendance logs are excluded
from this repo for privacy.