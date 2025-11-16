# VSLtoSentence -- Vietnamese Sign Language to Sentence

## 📌 Giới thiệu

VSLtoSentence là một hệ thống **chuyển Ngôn ngữ ký hiệu Việt Nam (VSL)**
thành **câu tiếng Việt có dấu hoàn chỉnh**.\
Dự án kết hợp **MediaPipe** (trích xuất 21 điểm mốc trên bàn tay) và mô
hình **XLM-RoBERTa cho việc thêm dấu tiếng Việt** để tạo ra quá trình
nhận diện và hậu xử lý chính xác.

------------------------------------------------------------------------

## 🎥 Video demo

📺 **YouTube Demo:** https://youtu.be/ODGaWmrHU34

------------------------------------------------------------------------

## 🧩 Kiến trúc hệ thống

Hệ thống gồm 3 phần chính:

### 1. **Trích xuất landmarks bằng MediaPipe**

-   Sử dụng Google MediaPipe để ghi lại **21 keypoints** của bàn tay.\
-   Các điểm mốc được chuẩn hóa và đưa vào mô hình phân loại để nhận
    dạng ký hiệu.

### 2. **Nhận dạng ký hiệu → chuỗi ký tự**

-   Model học sâu (TensorFlow/Keras) phân loại từng frame thành **ký
    tự** tương ứng.\

-   Một buffer tích lũy chuỗi ký tự không dấu, ví dụ:

        xinchaocacban

### 3. **Tách từ & thêm dấu bằng mô hình HuggingFace**

Dự án sử dụng mô hình của HuggingFace:\
🔗 https://huggingface.co/peterhung/vietnamese-accent-marker-xlm-roberta

Quy trình: - Tách từ từ chuỗi ký tự không dấu bằng giải thuật **Dynamic
Programming**\
- Tokenize bằng XLM-RoBERTa\
- Dự đoán nhãn dấu → tái tạo câu hoàn chỉnh

Ví dụ:

**Input:**

    xinchaocacban

**Output:**

    xin chào các bạn

------------------------------------------------------------------------

## 📂 Cấu trúc repo

    vsltosentence/
    │
    ├── extract_landmarks.py
    ├── Train.py
    ├── predict_realtime.py
    ├── outputTiengViet.py
    ├── selected_tags_names.txt
    ├── scaler.pkl
    ├── label_encoder.pkl
    └── best_vsl_landmarks_model.h5

------------------------------------------------------------------------

## 🚀 Cách chạy

### 1. Cài đặt môi trường

    pip install -r requirements.txt

### 2. Chạy nhận diện thời gian thực

    python predict_realtime.py

### 3. Khi xuất ra chuỗi ký tự, nhấn **Enter** để mô hình tách từ + thêm dấu.

------------------------------------------------------------------------

## 🔗 Tài nguyên liên quan

-   HuggingFace model:
    https://huggingface.co/peterhung/vietnamese-accent-marker-xlm-roberta\
-   Demo video: https://youtu.be/ODGaWmrHU34

------------------------------------------------------------------------

## 📝 Ghi chú

-   Repo hỗ trợ chuyển ngôn ngữ ký hiệu sang tiếng Việt có dấu.\
-   Cần mở rộng tập dữ liệu để tăng độ chính xác.
