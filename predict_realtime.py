# predict_realtime_tk.py
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
from collections import deque
import time
import os
import tkinter as tk
from tkinter import ttk
from PIL import ImageFont, ImageDraw, Image, ImageTk
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

# ==================== LOAD SIGN MODEL & PREPROCESSORS ====================

print("=" * 70)
print("Loading sign model and preprocessors...")

sign_model = tf.keras.models.load_model("best_vsl_landmarks_model.h5")
with open("label_encoder.pkl", "rb") as f:
    sign_label_encoder = pickle.load(f)
with open("scaler.pkl", "rb") as f:
    sign_scaler = pickle.load(f)

print(f"Sign classes: {list(sign_label_encoder.classes_)}")
print("=" * 70)

# ==================== MEDIAPIPE HANDS ====================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

def extract_landmarks(hand_landmarks):
    landmarks = []
    for landmark in hand_landmarks.landmark:
        landmarks.extend([landmark.x, landmark.y, landmark.z])
    return np.array(landmarks, dtype=np.float32)

# ==================== SMOOTHING FOR SIGN PREDICTION ====================

prediction_window = deque(maxlen=5)

def get_smoothed_prediction(current_pred):
    prediction_window.append(current_pred)
    if len(prediction_window) == 0:
        return current_pred
    return max(set(prediction_window), key=prediction_window.count)

def predict_sign(landmarks):
    landmarks = landmarks.reshape(1, -1)
    landmarks_scaled = sign_scaler.transform(landmarks)
    preds = sign_model.predict(landmarks_scaled, verbose=0)
    confidence = float(np.max(preds))
    cls = int(np.argmax(preds))
    label = sign_label_encoder.inverse_transform([cls])[0]
    if label == "dd":
        label = "đ"
    label = get_smoothed_prediction(label)
    return label, confidence

# ==================== VIETNAMESE ACCENT MODEL & UTILS ====================

def load_trained_transformer_model():
    model_path = "peterhung/vietnamese-accent-marker-xlm-roberta"
    tokenizer = AutoTokenizer.from_pretrained(model_path, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    return model, tokenizer

accent_model, accent_tokenizer = load_trained_transformer_model()
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
accent_model.to(device)
accent_model.eval()

def _load_tags_set(fpath):
    labels = []
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                labels.append(line)
    return labels

label_list = _load_tags_set("./selected_tags_names.txt")
TOKENIZER_WORD_PREFIX = "▁"

VIETNAMESE_DICT = {
    # Chao hoi & Giao tiep co ban
    'chao', 'cac', 'ban', 'toi', 'la', 
    'ten', 'gi', 'cam', 'on', 'khong', 'vang',
    'da', 'duoc', 'roi', 'oi', 'a', 'u', 'xin',
    
    # Dai tu & Xung ho
    'chi', 'ban', 'minh', 'chung', 
    'may', 'no', 'ho', 'nguoi',
    'ong', 'ba', 'chu', 'bac', 'co', 'di',
    'cau', 'mo', 'duong', 'thim',
    
    # Gia dinh
    'bo', 'me', 'gai', 
    'chi', 'ong', 'ba', 'noi', 'ngoai',
    'chau', 'bau', 'vo', 'chong', 'dinh',
    
    # Con nguoi & Dac diem
    'nguoi', 'dan', 'ba', 'tre', 'gia',
    'lon', 'nho', 'be', 'thap', 'gay',
    'map', 'dep', 'xau', 'tot', 'thong',
    'nu', 'gioi', 'tinh',
    
    # Dong tu thong dung
    'la', 'co', 'di', 'den', 've', 'len',
    'xuong', 'vao', 'lam', 'an', 'uong',
    'ngu', 'thuc', 'day', 'nhin', 'doc', 'viet', 'noi', 'hoi', 'tra', 'loi',
    'choi', 'hoc', 'day', 'biet', 'hieu',
    'yeu', 'thuong', 'ghet', 'thich', 'muon',
    'can', 'phai', 'nen', 'duoc', 'dung',
    'ngoi', 'dung', 'nam', 'chay', 'nhay',
    'mo', 'dong', 'bat', 'tat', 'mua', 'ban',
    'gui', 'nhan', 'goi', 'tim', 'kiem',
    
    # Tinh tu & Trang tu
    'dep', 'xau', 'tot', 'te', 'gioi',
    'lon', 'nho', 'thap', 'dai', 'ngan',
    'rong', 'hep', 'nang', 'nhe', 'cham',
    'nong', 'lanh', 'am', 'mat', 'kho', 'de',
    'rat', 'qua', 'lam', 'hoi', 'kha', 'tuong',
    'doi', 'nua', 'cung', 'da', 'dang', 'se',
    'vua', 'moi', 'cu', 'sap', 'chua',
    
    # Con so
    'khong', 'mot', 'bon', 'nam',
    'sau', 'bay', 'tam', 'chin', 'muoi',
    'tram', 'ngan', 'van', 'trieu', 'ty',
    'thu', 'lan', 'so', 'luong',
    
    # Thoi gian
    'gio', 'phut', 'giay', 'ngay', 'thang',
    'nam', 'tuan', 'thoi', 'khoang',
    'sang', 'chieu', 'toi', 'dem',
    'som', 'muon', 'mot',
    'truoc', 'luc', 'dang', 'roi',
    'buoi', 'dau', 'cuoi', 'giua',
    
    # Dia diem
    'nha', 'truong', 'lop', 'cong', 'so',
    'vien', 'benh', 'ngan', 'hang', 'cho',
    'sieu', 'thi', 'quan', 'ca', 'phe',
    'khach', 'san', 'duong', 'pho', 'hem',
    'thanh', 'tinh', 'huyen', 'xa', 'thi',
    'tran', 'lang', 'nong', 'thon', 'vung',
    'viet', 'ha', 'gon', 'da', 'nang',
    'noi', 'cho', 'cua', 'ngoai', 'tren',
    'duoi', 'truoc', 'ben', 'canh', 'gan',
    
    # Giao duc
    'hoc', 'giao', 'vien', 'thay', 'co',
    'bai', 'tap', 'kiem', 'diem',
    'vo', 'but', 'thu', 'vien', 'mon',
    'toan', 'van', 'ly', 'hoa', 'su',
    'dia', 'tieu', 'dai',
    
    # Cong viec
    'lam', 'viec', 'cong', 'van', 'phong',
    'hop', 'du', 'an', 'bao', 'luong',
    'nghi', 'phep', 'giai', 'quyet',
    
    # Do vat & Cong nghe
    'dien', 'thoai', 'may', 'tinh',
    'mang',
    'ung', 'dung', 'thu',
    'dien', 'tu', 'do', 'dung',
    'ao', 'quan', 'giay', 'dep', 'tu', 'ban',
    'ghe', 'giuong', 'cua', 'so', 'den',
    
    # Do an & Thuc uong
    'an', 'uong', 'com', 'pho', 'bun', 'banh',
    'mi', 'thit', 'ca', 'tom', 'trai', 'cay',
    'nuoc', 'tra', 'ca', 'phe', 'sua', 'ruou',
    'dan', 'man', 'nhat', 'ngot',
    
    # Suc khoe & Cam xuc
    'khoe', 'manh', 'om', 'dau', 'benh',
    'bac', 'si', 'cham', 'soc', 'kham',
    'buon', 've', 'gian', 'du', 'hanh',
    'phuc', 'kho', 'khan', 'met', 'moi',
    'lang', 'au', 'cang', 'thang',
    
    # Tu nghi van & Lien tu
    'gi', 'nao', 'dau', 'the',
    'nhu', 'nhieu', 'may', 'gio',
    'va', 'hoac', 'nhung', 'ma', 'neu', 'thi',
    'nen', 'vi', 'vay', 'the', 'de',
    'hon', 'bang', 'nhat', 'ca',
    
    # Dong vat & Thuc vat
    'cho', 'meo', 'ga', 'vit', 'lon', 'bo',
    'cay', 'co', 'la', 'canh', 'qua',
    
    # Mau sac
    'mau', 'do', 'vang', 'den', 'trang',
    'tim', 'hong', 'nau', 'xam',
    
    # The thao & Giai tri
    'choi', 'bong', 'da', 'ro', 'cau',
    'boi', 'chay', 'nhac', 'hat',
    
    # Tu khac thuong dung
    'cai', 'chiec', 'cuon', 'to', 'bo',
    'doi', 'cap', 'tam', 'canh', 'mieng',
    'quan', 'ao', 'chan', 'dau', 'mat',
    'mieng', 'mui', 'mat', 'long', 'bung',
    'y', 'kien', 'nghi', 'nghia', 'cach',
    'phuong', 'phap', 'van', 'de', 'su',
    'cuoc', 'song', 'doi', 'doi', 'dieu',
}
def segment_vietnamese_no_accent(text):
    """
    Tách từ tiếng Việt không dấu sử dụng Dynamic Programming
    """
    text = text.lower().strip()
    n = len(text)
    
    # dp[i] = (độ dài từ tốt nhất kết thúc tại i, vị trí bắt đầu từ đó)
    dp = [(-1, -1)] * (n + 1)
    dp[0] = (0, 0)
    
    # Duyệt qua từng vị trí
    for i in range(1, n + 1):
        # Thử tất cả các từ có thể kết thúc tại vị trí i
        for j in range(max(0, i - 15), i):  # Giới hạn độ dài từ <= 15
            word = text[j:i]
            if word in VIETNAMESE_DICT and dp[j][0] != -1:
                if dp[i][0] == -1 or dp[j][0] + 1 > dp[i][0]:
                    dp[i] = (dp[j][0] + 1, j)
    
    # Truy vết để lấy các từ
    if dp[n][0] == -1:
        # Không tách được, trả về từng ký tự
        return list(text)
    
    words = []
    pos = n
    while pos > 0:
        start_pos = dp[pos][1]
        if start_pos == pos:  # Không tách được đoạn này
            break
        words.append(text[start_pos:pos])
        pos = start_pos
    
    words.reverse()
    
    # Nếu không tách được hết, thêm phần còn lại
    if pos > 0:
        words.insert(0, text[:pos])
    
    return words if words else [text]

def chars_to_text(char_array):
    return "".join(char_array).lower()

def insert_accents(tokens, model, tokenizer):
    inputs = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    input_ids = inputs["input_ids"]
    subword_tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    subword_tokens = subword_tokens[1:-1]

    with torch.no_grad():
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)

    predictions = outputs["logits"].cpu().numpy()
    predictions = np.argmax(predictions, axis=2)
    predictions = predictions[0][1:-1]

    assert len(subword_tokens) == len(predictions)
    return subword_tokens, predictions

def merge_tokens_and_preds(tokens, predictions):
    merged_tokens_preds = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        label_indexes = {int(predictions[i])}
        if tok.startswith(TOKENIZER_WORD_PREFIX):
            tok_no_prefix = tok[len(TOKENIZER_WORD_PREFIX):]
            cur_word_toks = [tok_no_prefix]
            j = i + 1
            while j < len(tokens) and not tokens[j].startswith(TOKENIZER_WORD_PREFIX):
                cur_word_toks.append(tokens[j])
                label_indexes.add(int(predictions[j]))
                j += 1
            cur_word = "".join(cur_word_toks)
            merged_tokens_preds.append((cur_word, label_indexes))
            i = j
        else:
            merged_tokens_preds.append((tok, label_indexes))
            i += 1
    return merged_tokens_preds

def get_accented_words(merged_tokens_preds, label_list):
    accented_words = []
    for word_raw, label_indexes in merged_tokens_preds:
        word_accented = word_raw
        for label_index in label_indexes:
            tag_name = label_list[int(label_index)]
            raw, vowel = tag_name.split("-")
            if raw and raw in word_raw:
                word_accented = word_raw.replace(raw, vowel)
                break
        accented_words.append(word_accented)
    return accented_words

def process_char_array(char_array):
    """
    char_array: ví dụ ['x','i','n','c','h','a','o','c','a','c','b','a','n']
    """
    text_input = chars_to_text(char_array)
    tokens = segment_vietnamese_no_accent(text_input)
    subword_tokens, predictions = insert_accents(tokens, accent_model, accent_tokenizer)
    merged_tokens_preds = merge_tokens_and_preds(subword_tokens, predictions)
    accented_words = get_accented_words(merged_tokens_preds, label_list)
    result = " ".join(accented_words).strip()
    if result:
        result = result[0].upper() + result[1:]
        if result[-1] not in ".?!":
            result += "."
    return result

# ==================== TKINTER APPLICATION ====================

font_path = (
    "C:/Windows/Fonts/segoeui.ttf"
    if os.name == "nt"
    else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
)
overlay_font = ImageFont.truetype(font_path, 30)

class SignApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sign Language To Text Conversion")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.current_char = ""
        self.stable_count = 0
        self.STABLE_THRESHOLD = 5
        self.last_added_time = 0.0
        self.ADD_INTERVAL = 3.0  # giây giữa hai lần cộng ký tự
        self.char_buffer = []

        self.fps_time = time.time()

        self.build_ui()
        self.update_frame()
        self.root.bind("<Return>", self.on_enter_key)

    def build_ui(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        # Left: camera
        self.video_label = ttk.Label(main_frame)
        self.video_label.grid(row=0, column=0, padx=(0, 10), pady=(0, 10))

        # Right: skeleton canvas (chỉ vẽ landmarks)
        self.skeleton_size = (480, 480)
        self.skel_label = ttk.Label(main_frame)
        self.skel_label.grid(row=0, column=1, pady=(0, 10))

        # Bottom text area
        bottom_frame = ttk.Frame(main_frame)
        bottom_frame.grid(row=1, column=0, columnspan=2, sticky="ew")
        bottom_frame.columnconfigure(1, weight=1)

        ttk.Label(bottom_frame, text="Character :").grid(row=0, column=0, sticky="w")
        self.char_var = tk.StringVar(value="")
        ttk.Label(bottom_frame, textvariable=self.char_var).grid(
            row=0, column=1, sticky="w"
        )

        ttk.Label(bottom_frame, text="Sentence (no accents) :").grid(
            row=1, column=0, sticky="w"
        )
        self.raw_sentence_var = tk.StringVar(value="")
        ttk.Label(bottom_frame, textvariable=self.raw_sentence_var).grid(
            row=1, column=1, sticky="w"
        )

        ttk.Label(bottom_frame, text="Sentence (with accents) :").grid(
            row=2, column=0, sticky="w"
        )
        self.accent_sentence_var = tk.StringVar(value="")
        ttk.Label(
            bottom_frame,
            textvariable=self.accent_sentence_var,
            foreground="blue",
        ).grid(row=2, column=1, sticky="w")

        # Buttons
        btn_frame = ttk.Frame(bottom_frame)
        btn_frame.grid(row=3, column=0, columnspan=2, pady=(10, 0), sticky="e")

        self.clear_btn = ttk.Button(btn_frame, text="Clear", command=self.on_clear)
        self.clear_btn.grid(row=0, column=0, padx=5)

        self.enter_btn = ttk.Button(btn_frame, text="Enter", command=self.on_enter)
        self.enter_btn.grid(row=0, column=1, padx=5)

    def update_frame(self):
        if not self.cap.isOpened():
            self.root.after(30, self.update_frame)
            return

        ret, frame = self.cap.read()
        if not ret:
            self.root.after(30, self.update_frame)
            return

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        predicted_label = "No hand"
        confidence = 0.0

        # khung skeleton trắng
        skel_img = Image.new("RGB", self.skeleton_size, (255, 255, 255))
        skel_draw = ImageDraw.Draw(skel_img)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # predict sign
                landmarks = extract_landmarks(hand_landmarks)
                predicted_label, confidence = predict_sign(landmarks)

                # vẽ điểm lên skeleton
                points = []
                for lm in hand_landmarks.landmark:
                    x = int(lm.x * self.skeleton_size[0])
                    y = int(lm.y * self.skeleton_size[1])
                    points.append((x, y))
                for point in points:
                    skel_draw.ellipse(
                        (point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3),
                        fill=(0, 200, 0),
                    )

        # logic cộng dồn ký tự ổn định
        if predicted_label == self.current_char:
            self.stable_count += 1
        else:
            self.current_char = predicted_label
            self.stable_count = 0

        if (
            self.current_char not in ["No hand"]
            and self.stable_count >= self.STABLE_THRESHOLD
        ):
            now = time.time()
            if now - self.last_added_time >= self.ADD_INTERVAL:
                self.char_buffer.append(self.current_char)
                self.last_added_time = now
                self.stable_count = 0
                # in ra console để debug
                print("Added:", self.current_char, "->", "".join(self.char_buffer))

        # FPS
        fps = 1.0 / (time.time() - self.fps_time)
        self.fps_time = time.time()

        # overlay text lên frame camera
        frame_pil = Image.fromarray(rgb_frame)
        draw = ImageDraw.Draw(frame_pil)
        draw.text(
            (20, 20),
            f"Ký hiệu: {predicted_label}",
            font=overlay_font,
            fill=(0, 255, 0),
        )
        draw.text(
            (20, 60),
            f"FPS: {fps:.1f}",
            font=overlay_font,
            fill=(255, 255, 0),
        )
        frame_rgb = np.array(frame_pil)

        # cập nhật TKinter image
        imgtk = ImageTk.PhotoImage(image=Image.fromarray(frame_rgb))
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        skel_tk = ImageTk.PhotoImage(image=skel_img)
        self.skel_label.imgtk = skel_tk
        self.skel_label.configure(image=skel_tk)

        # cập nhật text
        self.char_var.set(self.current_char if self.current_char != "No hand" else "")
        self.raw_sentence_var.set("".join(self.char_buffer))

        self.root.after(10, self.update_frame)

    def on_clear(self):
        self.char_buffer.clear()
        self.raw_sentence_var.set("")
        self.accent_sentence_var.set("")

    def on_enter(self):
        if not self.char_buffer:
            return
        sentence = process_char_array(self.char_buffer)
        self.accent_sentence_var.set(sentence)

    def on_enter_key(self, event):
        self.on_enter()

    def on_close(self):
        if self.cap.isOpened():
            self.cap.release()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = SignApp(root)
    root.mainloop()
