# Hỗ trợ Chẩn đoán Ảnh X-quang Phổi kèm Giải thích Grad-CAM

> **Lưu ý quan trọng:** Sản phẩm chỉ mang tính học tập, nghiên cứu, **không dùng để chẩn đoán thực tế** trong y tế.

## 1. Giới thiệu bài toán
Hệ thống xây dựng mô hình học sâu sử dụng kiến trúc **ResNet-50** để phân loại ảnh X-quang ngực thành 2 lớp (`NORMAL` và `PNEUMONIA`) trên bộ dữ liệu *Chest X-Ray Pneumonia (Kaggle)*, kết hợp kỹ thuật xử lý mất cân bằng lớp (`Class Weights`) và trực quan hóa vùng tổn thương bằng **Grad-CAM**.

## 2. Cấu trúc dự án
```text
├── app/                  # Giao diện ứng dụng (nếu có)
├── notebooks/            # Notebook Colab lưu kèm toàn bộ kết quả chạy (TTNT_BTL.ipynb)
├── outputs/figures/      # Biểu đồ đánh giá, ảnh bản đồ nhiệt Grad-CAM và nhận xét lỗi
├── src/                  # Mã nguồn huấn luyện, đánh giá, Grad-CAM và phân tích dữ liệu
├── requirements.txt      # Các thư viện cần thiết
└── README.md             # Tài liệu mô tả dự án
```

## 3. Hướng dẫn cài đặt & chạy
```bash
pip install -r requirements.txt

# 1. Kiểm tra dữ liệu & tính trọng số lớp
python -m src.common

# 2. Huấn luyện mô hình ResNet-50
python -m src.train --model resnet50 --epochs 15

# 3. Đánh giá mô hình trên tập Test
python -m src.evaluate --model resnet50

# 4. Sinh ảnh trực quan hóa Grad-CAM và phân tích lỗi
python -m src.gradcam --model resnet50 --method gradcam --k 4
```

## 4. Kết quả thực nghiệm (Tập Test - 624 ảnh)
* **Phân chia dữ liệu:** Train `4,433` ảnh | Validation `783` ảnh | Test `624` ảnh (234 `NORMAL`, 390 `PNEUMONIA`).
* **Trọng số lớp (Class Weights):** `[1.944, 0.673]`.

| Chỉ số đánh giá (Threshold = 0.5) | Giá trị |
| :--- | :---: |
| **Accuracy** | **89.10%** |
| **Sensitivity (Recall)** | **99.23%** |
| **Specificity** | **72.22%** |
| **Precision** | **85.62%** |
| **F1-Score** | **91.92%** |
| **ROC-AUC** | **98.06%** |