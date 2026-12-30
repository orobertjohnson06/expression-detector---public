import cv2
import os
import sys

label = input("Enter expression label, use underscores instead of spaces: ").strip()
person = input("Enter your first name, use underscores instead of spaces: ").strip()

save_dir = f"dataset/{label}"
os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0,cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Could not open webcam.")
    exit()

def resource_path(relative_path):
    if hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

cascade_path = resource_path("haarcascade_frontalface_default.xml")

face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    print("Could not load Haar cascade file.")
    print(f"Tried path: {cascade_path}")
    input("Press Enter to close...")
    exit()

count = len(os.listdir(save_dir))
print(save_dir)

while True:

    status, frame = cap.read()
    if not status:
        break

    display_frame = frame.copy()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100)
    )

    cv2.putText(display_frame, f"Collecting: {label}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.putText(display_frame, "Press S to save | Press Q to quit", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    for (x, y, w, h) in faces:
        cv2.rectangle(display_frame, (x, y), (x + w, y + h),
                      (255, 255, 255), 2)

    cv2.imshow("Collect Data", display_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        if len(faces) == 0:
            print("No face detected. Try again.")
            continue

        x, y, w, h = faces[0]

        face_img = frame[y:y + h, x:x + w]

        face_img = cv2.resize(face_img, (224, 224))


        filename = f"{save_dir}/{person}_{label}_{count}.jpg"
        
        cv2.imwrite(filename, face_img)

        print(f"Saved {filename}")
        count += 1

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

