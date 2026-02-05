import cv2
import numpy as np
from collections import deque, Counter
from tensorflow.keras.models import load_model

# ---------- LOAD MODEL ----------
model = load_model("mini_xception.h5", compile=False)
print("✅ Mini-Xception model loaded")

# ---------- FACE DETECTOR ----------
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# ---------- EMOTION LABELS ----------
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# ---------- SMOOTHING BUFFER ----------
emotion_buffer = deque(maxlen=10)  # remembers last 10 predictions

# ---------- WEBCAM ----------
cap = cv2.VideoCapture(0)
import time
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (64, 64))   # Mini-Xception needs 64x64
        face = face / 255.0
        face = np.reshape(face, (1, 64, 64, 1))

        preds = model.predict(face, verbose=0)[0]
        confidence = np.max(preds)
        emotion_idx = np.argmax(preds)

        # Add to smoothing buffer
        emotion_buffer.append(emotion_idx)
        most_common_emotion = Counter(emotion_buffer).most_common(1)[0][0]
        emotion = emotion_labels[most_common_emotion]

        # Draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Show emotion + confidence
        text = f"{emotion} ({confidence*100:.1f}%)"
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time

        cv2.putText(frame, f"FPS: {int(fps)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)


    cv2.imshow("Real-Time Emotion Detection System", frame)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
