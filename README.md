# AI Face Gender Recognition System

## Project Overview

This project is a real-time AI-based Face Recognition and Gender Detection System developed using Python, OpenCV, and InsightFace.

The system can:

* Register users using webcam
* Capture facial images
* Train face recognition model
* Detect faces in real-time
* Predict:

  * Name
  * Gender
  * Confidence Accuracy
* Store attendance automatically in CSV format

---

# Technologies Used

* Python
* OpenCV
* InsightFace
* NumPy
* Pandas
* ONNX Runtime

---

# Project Structure

```bash
AI-Face-Gender-Recognition/
│
├── app/
│   ├── register_user.py
│   ├── train_model.py
│   └── recognize.py
│
├── datasets/
│   └── faces/
│
├── models/
│   └── face_db.pkl
│
├── outputs/
│   └── attendance.csv
│
├── requirements.txt
└── README.md
```

---

# Features

* Real-time webcam face detection
* Face recognition using embeddings
* Automatic gender detection
* Accuracy percentage display
* Unknown person detection
* Attendance CSV generation
* Smooth webcam performance

---

# Installation

## Step 1 — Clone Repository

```bash
git clone https://github.com/yourusername/AI-Face-Gender-Recognition.git
```

---

## Step 2 — Open Project Folder

```bash
cd AI-Face-Gender-Recognition
```

---

## Step 3 — Create Virtual Environment

```bash
python -m venv venv
```

---

## Step 4 — Activate Virtual Environment

### Windows

```bash
venv\Scripts\activate
```

---

## Step 5 — Install Required Libraries

```bash
pip install -r requirements.txt
```

---

# Required Libraries

```bash
opencv-python
insightface
onnxruntime
numpy
pandas
```

---

# Usage

## Register User

Run:

```bash
python app/register_user.py
```

Enter user name and capture face images.

---

## Train Model

Run:

```bash
python app/train_model.py
```

This creates:

```bash
models/face_db.pkl
```

---

## Start Recognition System

Run:

```bash
python app/recognize.py
```

---

# Output
<img width="1920" height="1020" alt="image" src="https://github.com/user-attachments/assets/da7b123e-6618-47ea-b630-402c7b1b1392" />

The system displays:

* Name
* Gender
* Confidence Score
* Accuracy Level

Example:

```bash
Akhila | Female | 96.4%
```

Attendance is saved automatically in:

```bash
outputs/attendance.csv
```

---

# Accuracy Levels

| Confidence | Accuracy |
| ---------- | -------- |
| 85% - 100% | High     |
| 70% - 84%  | Medium   |
| Below 70%  | Low      |


# Future Enhancements

* GPU acceleration
* Cloud database integration
* Mobile application support
* Emotion detection
* Multiple camera support

---

# Author

Developed using Python, OpenCV, and AI-based Face Recognition technologies.
