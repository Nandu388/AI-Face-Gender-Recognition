import os
import cv2
import pickle
import numpy as np

from insightface.app import FaceAnalysis

# =========================================
# LOAD MODEL
# =========================================

app = FaceAnalysis()

app.prepare(
    ctx_id=0,
    det_size=(160,160)
)

database = {}

dataset = "datasets/faces"

print("\nTraining Started...\n")

# =========================================
# LOOP USERS
# =========================================

for person in os.listdir(dataset):

    person_folder = os.path.join(
        dataset,
        person
    )

    embeddings = []

    print(f"Training: {person}")

    for img_name in os.listdir(person_folder):

        img_path = os.path.join(
            person_folder,
            img_name
        )

        image = cv2.imread(img_path)

        if image is None:
            continue

        image = cv2.resize(
            image,
            (320,320)
        )

        faces = app.get(image)

        if len(faces) > 0:

            embeddings.append(
                faces[0].embedding
            )

    if len(embeddings) > 0:

        database[person] = np.mean(
            embeddings,
            axis=0
        )

        print(f"{person} Trained")

# =========================================
# SAVE DATABASE
# =========================================

os.makedirs(
    "models",
    exist_ok=True
)

with open(
    "models/face_db.pkl",
    "wb"
) as f:

    pickle.dump(
        database,
        f
    )

print("\nTraining Complete")