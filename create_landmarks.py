import cv2
import os
import csv
import mediapipe as mp

DATASET_DIR = "dataset"
OUTPUT_CSV = "expression_landmarks.csv"

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

data = []

for label in os.listdir(DATASET_DIR):
    label_path = os.path.join(DATASET_DIR, label)

    if not os.path.isdir(label_path):
        continue

    for image_name in os.listdir(label_path):
        image_path = os.path.join(label_path, image_name)

        image = cv2.imread(image_path)

        if image is None:
            print(f"Could not read image: {image_path}")
            continue

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = face_mesh.process(rgb_image)

        if not results.multi_face_landmarks:
            print(f"No face landmarks found in: {image_path}")
            continue

        face_landmarks = results.multi_face_landmarks[0]

        row = []

        for landmark in face_landmarks.landmark:
            row.append(landmark.x)
            row.append(landmark.y)
            row.append(landmark.z)

        row.append(label)
        data.append(row)

face_mesh.close()

num_landmarks = 478  # because refine_landmarks=True
header = []

for i in range(num_landmarks):
    header.append(f"x_{i}")
    header.append(f"y_{i}")
    header.append(f"z_{i}")

header.append("label")

with open(OUTPUT_CSV, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(header)
    writer.writerows(data)

print(f"Saved CSV as {OUTPUT_CSV}")
print(f"Total rows saved: {len(data)}")