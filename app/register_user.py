import os
import cv2

# =========================================
# CREATE DATASET FOLDER
# =========================================

os.makedirs(
    "datasets/faces",
    exist_ok=True
)

# =========================================
# ENTER NAME ONLY
# =========================================

name = input(
    "Enter Person Name: "
)

path = f"datasets/faces/{name}"

os.makedirs(path, exist_ok=True)

# =========================================
# START CAMERA
# =========================================

cam = cv2.VideoCapture(
    0,
    cv2.CAP_DSHOW
)

count = 0

print("\nCapturing Faces...\n")

while True:

    ret, frame = cam.read()

    if not ret:
        break

    # =====================================
    # SHOW CAMERA
    # =====================================

    cv2.imshow(
        "Register User",
        frame
    )

    # =====================================
    # SAVE IMAGE
    # =====================================

    count += 1

    face = cv2.resize(
        frame,
        (224,224)
    )

    cv2.imwrite(
        f"{path}/{count}.jpg",
        face
    )

    # =====================================
    # DISPLAY COUNT
    # =====================================

    print(f"Captured Image: {count}")

    # =====================================
    # EXIT CONDITIONS
    # =====================================

    if cv2.waitKey(1) == 27:
        break

    if count >= 50:
        break

cam.release()
cv2.destroyAllWindows()

print("\nRegistration Complete")

