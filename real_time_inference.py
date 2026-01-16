import cv2
import numpy as np
from tensorflow import keras

MODEL_PATH = "fine_tuned_model.keras"  # baseline_model.keras, transfer_model.keras, fine_tuned_model.keras

# Cargar modelo y etiquetas
model = keras.models.load_model(MODEL_PATH)
classes = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

IMG_SIZE = (224, 224)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("No se pudo abrir la cámara")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        pad = int(0.2 * w)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(frame.shape[1], x + w + pad)
        y2 = min(frame.shape[0], y + h + pad)
        face = frame[y1:y2, x1:x2]
        face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(face_gray, IMG_SIZE)
        face_norm = face_resized.astype('float32') / 255.0
        face_norm = np.expand_dims(face_norm, axis=-1)
        face_batch = np.expand_dims(face_norm, axis=0)
        preds = model.predict(face_batch)
        idx = np.argmax(preds[0])
        label = classes[idx]
        prob = preds[0][idx]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {prob:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow('Emotion Recognition', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()