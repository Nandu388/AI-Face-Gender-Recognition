import os
import cv2
import pickle
import numpy as np
import pandas as pd

from datetime import datetime
from insightface.app import FaceAnalysis

# =========================================
# LOAD MODEL
# =========================================

app = FaceAnalysis()

app.prepare(
    ctx_id=0,
    det_size=(160,160)
)

# =========================================
# LOAD DATABASE
# =========================================

with open(
    "models/face_db.pkl",
    "rb"
) as f:

    database = pickle.load(f)

# =========================================
# CREATE OUTPUT FOLDER
# =========================================

os.makedirs(
    "outputs",
    exist_ok=True
)

# =========================================
# START CAMERA
# =========================================

cam = cv2.VideoCapture(
    0,
    cv2.CAP_DSHOW
)

cam.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    640
)

cam.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    480
)

attendance = set()

frame_count = 0

print("\nRecognition Started\n")

# =========================================
# MAIN LOOP
# =========================================

while True:

    ret, frame = cam.read()

    if not ret:
        break

    frame_count += 1

    # =====================================
    # SKIP FRAMES FOR SPEED
    # =====================================

    if frame_count % 2 != 0:
        continue

    # =====================================
    # DETECT FACES
    # =====================================

    faces = app.get(frame)

    for face in faces:

        emb = face.embedding

        best_name = "Unknown"
        best_score = 0

        # =================================
        # MATCH FACE
        # =================================

        for name, db_emb in database.items():

            score = np.dot(
                emb,
                db_emb
            ) / (
                np.linalg.norm(emb)
                * np.linalg.norm(db_emb)
            )

            if score > best_score:

                best_score = score
                best_name = name

        confidence = best_score * 100

        # =================================
        # UNKNOWN PERSON
        # =================================

        if confidence < 70:

            best_name = "Unknown"

        # =================================
        # GENDER DETECTION
        # =================================

        gender = (
            "Female"
            if face.gender == 0
            else "Male"
        )

        # =================================
        # ACCURACY LEVEL
        # =================================

        if confidence >= 85:

            status = "High"

        elif confidence >= 70:

            status = "Medium"

        else:

            status = "Low"

        # =================================
        # FACE BOX
        # =================================

        box = face.bbox.astype(int)

        x1, y1, x2, y2 = box

        # =================================
        # DRAW RECTANGLE
        # =================================

        cv2.rectangle(
            frame,
            (x1,y1),
            (x2,y2),
            (0,255,0),
            2
        )

        # =================================
        # DISPLAY TEXT
        # =================================

        text = (
            f"{best_name} | "
            f"{gender} | "
            f"{confidence:.1f}%"
        )

        cv2.putText(
            frame,
            text,
            (x1,y1-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0,255,255),
            2
        )

        cv2.putText(
            frame,
            f"Accuracy: {status}",
            (x1,y2+25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255,255,0),
            2
        )

        # =================================
        # TERMINAL OUTPUT
        # =================================

        print(
            f"\nName       : {best_name}"
        )

        print(
            f"Gender     : {gender}"
        )

        print(
            f"Confidence : {confidence:.2f}%"
        )

        print(
            f"Accuracy   : {status}"
        )

        print("--------------------------------")

        # =================================
        # SAVE ATTENDANCE
        # =================================

        if best_name != "Unknown":

            if best_name not in attendance:

                attendance.add(best_name)

                row = {
                    "UserID": best_name,
                    "Gender": gender,
                    "Date": str(datetime.now().date()),
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Confidence": confidence,
                    "Accuracy": status
                }

                df = pd.DataFrame([row])

                csv_path = (
                    "outputs/attendance.csv"
                )

                if os.path.exists(csv_path):

                    df.to_csv(
                        csv_path,
                        mode="a",
                        header=False,
                        index=False
                    )

                else:

                    df.to_csv(
                        csv_path,
                        index=False
                    )

    # =====================================
    # SHOW CAMERA
    # =====================================

    cv2.imshow(
        "AI Face Recognition",
        frame
    )

    # =====================================
    # EXIT
    # =====================================

    key = cv2.waitKey(1)

    if key == 27:
        break

cam.release()

cv2.destroyAllWindows()

print("\nSystem Closed")