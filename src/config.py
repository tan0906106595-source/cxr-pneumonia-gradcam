"""Cấu hình chung cho cả nhóm.

CHỈ NGƯỜI 5 được sửa file này. Cần đổi gì thì báo người 5.
Mọi giá trị ở đây là "hợp đồng": cả 5 người dùng chung, không tự đổi.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- Dữ liệu
# Thư mục chứa train/ val/ test/, mỗi thư mục có NORMAL/ và PNEUMONIA/.
# Có thể đặt biến môi trường CXR_DATA_DIR để trỏ tới nơi khác.
# Đường dẫn Kaggle bên dưới là dự đoán, hãy chạy `python -m src.common` để kiểm tra.
_DATA_CANDIDATES = [
    os.environ.get("CXR_DATA_DIR", ""),
    str(ROOT / "data" / "chest_xray"),
    "/kaggle/input/chest-xray-pneumonia/chest_xray",
    "/kaggle/input/chest-xray-pneumonia/chest_xray/chest_xray",
]


def find_data_dir() -> Path:
    for c in _DATA_CANDIDATES:
        if c and (Path(c) / "train").is_dir() and (Path(c) / "test").is_dir():
            return Path(c)
    return ROOT / "data" / "chest_xray"


DATA_DIR = find_data_dir()

# ------------------------------------------------------------------ Nhãn
# ImageFolder sắp xếp theo chữ cái nên NORMAL = 0, PNEUMONIA = 1.
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
NUM_CLASSES = 2
POSITIVE_CLASS = 1          # PNEUMONIA là lớp "dương tính" khi tính recall, specificity, AUC
THRESHOLD = 0.5             # ngưỡng xác suất PNEUMONIA

# ----------------------------------------------------------- Tiền xử lý
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]   # chuẩn hóa ImageNet
STD = [0.229, 0.224, 0.225]
SEED = 42
VAL_RATIO = 0.15               # val gốc của Kaggle chỉ ~16 ảnh nên tách 15% từ train

# -------------------------------------------------------------- Mô hình
SUPPORTED_MODELS = ("resnet50", "densenet121", "baseline_cnn")

# ------------------------------------------------------------ Đầu ra
OUTPUT_DIR = ROOT / "outputs"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
FIG_DIR = OUTPUT_DIR / "figures"


def ckpt_path(name: str) -> Path:
    return CKPT_DIR / f"{name}.pth"


def history_path(name: str) -> Path:
    return OUTPUT_DIR / f"history_{name}.json"


def metrics_path(name: str) -> Path:
    return OUTPUT_DIR / f"metrics_{name}.json"


def preds_path(name: str) -> Path:
    return OUTPUT_DIR / f"preds_{name}.csv"


def ensure_dirs() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------ Tuyên bố miễn trừ
DISCLAIMER_VN = (
    "Chỉ dùng cho mục đích học tập. Không dùng để chẩn đoán y khoa thực tế. "
    "Kết quả dự đoán và bản đồ nhiệt Grad-CAM không phải là chẩn đoán "
    "và không thay thế đánh giá của bác sĩ."
)
DISCLAIMER_EN = "For educational purposes only. Not intended for real-world medical diagnosis."
DISCLAIMER_SHORT = "Chỉ dùng cho mục đích học tập. Không dùng để chẩn đoán y khoa thực tế."
