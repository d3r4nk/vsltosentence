from flask import Flask, render_template_string, request, jsonify
import cv2
import numpy as np
import base64
import tensorflow as tf
import mediapipe as mp
import pickle
from collections import deque

# ======================================================
# 🔹 Load model và các preprocessing tool
# ======================================================
print("="*70)
print("🔄 Đang tải model và các thành phần xử lý...")
model = tf.keras.models.load_model("vsl_landmarks_model.h5", compile=False)

with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

print(f"✅ Classes: {list(label_encoder.classes_)}")
print("="*70)

# ======================================================
# 🔹 Khởi tạo Mediapipe
# ======================================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ======================================================
# 🔹 Hàm xử lý frame (dự đoán ký hiệu)
# ======================================================
def extract_landmarks(hand_landmarks):
    landmarks = []
    for landmark in hand_landmarks.landmark:
        landmarks.extend([landmark.x, landmark.y, landmark.z])
    return np.array(landmarks)

prediction_window = deque(maxlen=5)

def get_smoothed_prediction(current_pred):
    prediction_window.append(current_pred)
    if len(prediction_window) > 0:
        return max(set(prediction_window), key=prediction_window.count)
    return current_pred

def detect_sign_language(frame):
    # Convert BGR → RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if not results.multi_hand_landmarks:
        return "Không phát hiện tay", 0.0

    for hand_landmarks in results.multi_hand_landmarks:
        landmarks = extract_landmarks(hand_landmarks)
        landmarks = landmarks.reshape(1, -1)
        landmarks_scaled = scaler.transform(landmarks)

        preds = model.predict(landmarks_scaled, verbose=0)
        confidence = float(np.max(preds))
        cls = np.argmax(preds)
        label = label_encoder.inverse_transform([cls])[0]
        if label == "dd":
            label = "đ"

        label = get_smoothed_prediction(label)
        return f"{label} ({confidence*100:.1f}%)", confidence

    return "Không xác định", 0.0

# ======================================================
# 🔹 Flask Web App
# ======================================================
app = Flask(__name__)

# Toàn bộ HTML giao diện được nhúng vào đây (copy từ app.py)
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Hệ Thống Phiên Dịch Người Khiếm Thính</title>
<script src="https://cdn.tailwindcss.com"></script>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
</head>
<body class="bg-gradient-to-br from-blue-50 to-indigo-100 min-h-screen">
<header class="bg-white shadow-md">
<div class="max-w-6xl mx-auto px-4 py-6 flex items-center justify-center space-x-3">
<i class="fas fa-hands text-indigo-600 text-4xl"></i>
<h1 class="text-3xl font-bold text-gray-800">Hệ Thống Phiên Dịch Người Khiếm Thính</h1>
</div>
</header>
<div class="max-w-6xl mx-auto p-6">
<div class="grid grid-cols-1 md:grid-cols-2 gap-6 mb-6">
<!-- Camera -->
<div class="bg-white rounded-2xl shadow-xl p-6">
<h2 class="text-2xl font-bold mb-4 text-gray-800"><i class="fas fa-video text-blue-600 mr-2"></i>Ngôn Ngữ Ký Hiệu</h2>
<video id="video" autoplay class="w-full h-72 bg-gray-900 rounded-xl object-cover"></video>
<canvas id="canvas" class="hidden"></canvas>
<button onclick="toggleCamera()" id="camera-btn" class="w-full mt-4 bg-gradient-to-r from-blue-500 to-blue-600 text-white py-4 rounded-xl font-semibold">Bật Camera</button>
<div id="sign-result" class="mt-4 p-4 bg-blue-50 rounded-xl hidden">
<p class="text-sm text-gray-600 mb-1">Phát hiện:</p>
<p class="text-2xl font-bold text-blue-600" id="sign-text"></p>
</div>
</div>
<!-- Microphone -->
<div class="bg-white rounded-2xl shadow-xl p-6">
<h2 class="text-2xl font-bold mb-4 text-gray-800"><i class="fas fa-microphone text-green-600 mr-2"></i>Giọng Nói → Văn Bản</h2>
<div id="mic-display" class="h-72 bg-gradient-to-br from-green-50 to-green-100 rounded-xl flex items-center justify-center mb-4">
<p class="text-gray-500">Nhấn nút để bắt đầu</p>
</div>
<button onclick="toggleSpeech()" id="speech-btn" class="w-full bg-gradient-to-r from-green-500 to-green-600 text-white py-4 rounded-xl font-semibold">Bắt Đầu Ghi Âm</button>
<div id="speech-result" class="mt-4 p-4 bg-green-50 rounded-xl hidden">
<p class="text-sm text-gray-600 mb-1">Nhận diện:</p>
<p class="text-2xl font-bold text-green-600" id="speech-text"></p>
</div>
</div>
</div>
<div class="bg-white rounded-2xl shadow-xl p-8 mb-6">
<h2 class="text-2xl font-bold mb-6 text-gray-800"><i class="fas fa-comment-dots text-indigo-600 mr-2"></i>Văn Bản Phiên Dịch</h2>
<div id="translation-display" class="bg-gradient-to-r from-indigo-50 to-purple-50 p-6 rounded-xl min-h-32 flex items-center justify-center">
<p class="text-gray-400 text-lg">Chưa có phiên dịch nào...</p>
</div>
</div>
</div>
<script>
let cameraActive=false;let recognition=null;
async function toggleCamera(){
const video=document.getElementById('video');
const btn=document.getElementById('camera-btn');
if(!cameraActive){
try{
const stream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480}});
video.srcObject=stream;cameraActive=true;
btn.innerHTML="Dừng Camera";
cameraInterval=setInterval(async()=>{
const canvas=document.getElementById('canvas');
canvas.width=video.videoWidth;canvas.height=video.videoHeight;
const ctx=canvas.getContext('2d');ctx.drawImage(video,0,0);
const imageData=canvas.toDataURL('image/jpeg');
const res=await fetch('/detect-sign',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:imageData})});
const data=await res.json();
if(data.text){document.getElementById('sign-text').textContent=data.text;
document.getElementById('sign-result').classList.remove('hidden');
document.getElementById('translation-display').innerHTML='<p class="text-blue-600 text-3xl font-bold">'+data.text+'</p>';
}},3000);
}catch(e){alert("Không thể bật camera");}
}else{
if(video.srcObject){video.srcObject.getTracks().forEach(t=>t.stop());}
cameraActive=false;btn.innerHTML="Bật Camera";clearInterval(cameraInterval);
}}
function toggleSpeech(){
if(!('webkitSpeechRecognition'in window)&&!('SpeechRecognition'in window)){alert('Trình duyệt không hỗ trợ nhận diện giọng nói');return;}
const SpeechRecognition=window.SpeechRecognition||window.webkitSpeechRecognition;
recognition=new SpeechRecognition();recognition.lang='vi-VN';
recognition.onresult=function(e){
let final='';for(let i=e.resultIndex;i<e.results.length;i++){
if(e.results[i].isFinal){final+=e.results[i][0].transcript;}}
if(final){
document.getElementById('speech-text').textContent=final;
document.getElementById('speech-result').classList.remove('hidden');
document.getElementById('translation-display').innerHTML='<p class="text-green-600 text-3xl font-bold">'+final+'</p>';
}};recognition.start();}
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/detect-sign", methods=["POST"])
def detect_sign():
    try:
        data = request.get_json()
        image_data = data.get("image")
        image_bytes = base64.b64decode(image_data.split(",")[1])
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        text, conf = detect_sign_language(frame)
        return jsonify({"success": True, "text": text})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == "__main__":
    print("="*70)
    print("🚀 Flask Realtime Sign Language System")
    print("📱 Mở trình duyệt: http://localhost:5000")
    print("="*70)
    app.run(host="0.0.0.0", port=5000, debug=False)
