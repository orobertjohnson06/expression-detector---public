import cv2
import mediapipe as mp
import joblib
import numpy as np
import os


# Load trained model

model = joblib.load("expression_model.pkl")



expression_folder = "expressions"

#face setup

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# Webcam setup

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Could not open webcam.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


def get_landmark_row(face_landmarks):
    """
    Converts MediaPipe face landmarks into one flat list:
    x_0, y_0, z_0, x_1, y_1, z_1, ...
    """
    row = []

    for landmark in face_landmarks.landmark:
        row.append(landmark.x)
        row.append(landmark.y)
        row.append(landmark.z)

    return row


def load_expression(label, width=300, height=300):

    path = os.path.join(expression_folder, label + ".jpg")

    if os.path.exists(path):
        image = cv2.imread(path)

        if image is not None:
            image = cv2.resize(image, (width, height))
            return image

    return None


def make_prediction(landmark_row):
    """
    Uses the trained model to predict the expression.
    """
    
    input_array = np.array([landmark_row])

    prediction = model.predict(input_array)[0]

    all_confidences = {}

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_array)[0]

        for label, probability in zip(model.classes_, probabilities):
            all_confidences[label] = probability

    return prediction, all_confidences


while True:
    status, frame = cap.read()

    if not status:
        print("Could not read from webcam.")
        break

    frame = cv2.flip(frame, 1)

    display_frame = frame.copy()

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb_frame)

    predicted_label = "No face detected"
    all_confidences = {}

    expression_image = np.zeros((300, 300, 3), dtype=np.uint8)

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]

        landmark_row = get_landmark_row(face_landmarks)

        predicted_label, all_confidences = make_prediction(landmark_row)

        loaded_expression = load_expression(predicted_label)

        if loaded_expression is not None:
            expression_image = loaded_expression
        else:
            cv2.putText(
                expression_image,
                "No expression image",
                (30, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

        # Draw face landmarks lightly
        for landmark in face_landmarks.landmark:
            h, w, _ = display_frame.shape
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(display_frame, (x, y), 1, (255, 255, 255), -1)

    # Text on webcam frame
    cv2.putText(
        display_frame,
        f"Prediction: {predicted_label}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    y_position = 75

    sorted_confidences = sorted(
        all_confidences.items(),
        key=lambda item: item[1],
        reverse=True
    )

    for label, probability in sorted_confidences:
        text = f"{label}: {probability * 100:.1f}%"

        cv2.putText(
            display_frame,
            text,
            (20, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        y_position += 30

    cv2.putText(
        display_frame,
        "Press Q to quit",
        (20, y_position + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Resize webcam frame to match expression height
    webcam_display = cv2.resize(display_frame, (640, 480))
    expression_display = cv2.resize(expression_image, (480, 480))

    combined = np.hstack((webcam_display, expression_display))

    cv2.imshow("Expression Detector", combined)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cap.release()
face_mesh.close()
cv2.destroyAllWindows()