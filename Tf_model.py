import cv2, mediapipe as mp, numpy as np, pickle, time, os
from collections import deque
from PIL import ImageFont, ImageDraw, Image
import tensorflow as tf

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Load model
interpreter = tf.lite.Interpreter(model_path="vsl_landmarks_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

def predict_tflite(data):
    interpreter.set_tensor(input_details[0]['index'], data.astype(np.float32))
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])

# Font path
font_path = "C:/Windows/Fonts/segoeui.ttf" if os.name == "nt" else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font = ImageFont.truetype(font_path, 30)

# ==== Buffer logic ====
text_buffer = ""
current_char = None
stable_count = 0
STABLE_THRESHOLD = 5
frame_counter = 0


last_added_time = 0
ADD_INTERVAL = 3.0  # giây
# ==== Video ====
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
fps_time = time.time()

def extract_landmarks(hand_landmarks):
    return np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    predicted_label, conf = "No hand", 0.0
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                   mp_style.get_default_hand_landmarks_style(),
                                   mp_style.get_default_hand_connections_style())
            landmarks = extract_landmarks(hand_landmarks).reshape(1, -1)
            landmarks_scaled = scaler.transform(landmarks)
            preds = predict_tflite(landmarks_scaled)
            conf = float(np.max(preds))
            label = label_encoder.inverse_transform([np.argmax(preds)])[0]
            if label == "dd": label = "đ"
            predicted_label = label

    # ====== Cộng dồn thành câu ======
    if predicted_label == current_char:
        stable_count += 1
    else:
        current_char = predicted_label
        stable_count = 0



    # Trong vòng while:
    if stable_count >= STABLE_THRESHOLD and predicted_label not in ["No hand"]:
        current_time = time.time()
        if current_time - last_added_time >= ADD_INTERVAL:
            text_buffer += predicted_label
            last_added_time = current_time
            stable_count = 0
            print("🆕 Added:", predicted_label, "→", text_buffer)

    # FPS
    fps = 1 / (time.time() - fps_time)
    fps_time = time.time()

    # ==== Hiển thị ====
    frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(frame_pil)
    draw.text((20, 20), f"Ký hiệu: {predicted_label}", font=font, fill=(0,255,0))
    draw.text((20, 60), f"Câu: {text_buffer}", font=font, fill=(255,255,255))
    draw.text((20, 100), f"FPS: {fps:.1f}", font=font, fill=(255,255,0))
    frame = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)

    cv2.imshow("Sign Sentence Builder", frame)
    key = cv2.waitKey(1) & 0xFF
    if key in [ord('q'), 27]: break
    elif key == ord(' '): text_buffer += " "
    elif key == ord('\b') or key == ord('x'): text_buffer = text_buffer[:-1]
    elif key == ord('c'): text_buffer = ""  # clear buffer

cap.release()
cv2.destroyAllWindows()
print("✅ Done.")
