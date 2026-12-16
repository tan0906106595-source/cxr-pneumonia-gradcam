"""NGƯỜI 5: dự đoán cho ứng dụng demo (phần ứng dụng và thiết kế hệ thống).

Phần giới hạn và rủi ro: người 5 làm chủ docs/GIOI_HAN_RUI_RO.md (mỗi người viết mục của mình),
hiển thị ở trang app 6_Gioi_han_rui_ro.py.

Hợp đồng:
- validate_image(pil_image) -> (hop_le: bool, thong_bao: str)   kiểm tra sơ bộ, KHÔNG đảm bảo là X-quang phổi
- load_model(model_name="resnet50") -> (model, da_huan_luyen: bool)
- predict(model, pil_image) -> (nhãn, {tên_lớp: xác suất})
"""
import numpy as np

from src import config as cfg

MIN_SIDE = 128
MAX_COLOR_SPREAD = 25.0  # độ lệch trung bình giữa các kênh màu (thang 0-255); X-quang thường gần như xám


def validate_image(pil_image):
    """Kiểm tra sơ bộ ảnh tải lên. Chỉ loại ảnh quá nhỏ hoặc rõ ràng là ảnh màu."""
    if pil_image is None:
        return False, "Chưa có ảnh."
    w, h = pil_image.size
    if min(w, h) < MIN_SIDE:
        return False, f"Ảnh quá nhỏ ({w}x{h}), cần cạnh ngắn tối thiểu {MIN_SIDE} px."
    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.float32)
    spread = float((rgb.max(axis=2) - rgb.min(axis=2)).mean())
    if spread > MAX_COLOR_SPREAD:
        return False, "Ảnh có vẻ là ảnh màu, không giống ảnh X-quang (thường là ảnh xám). Vui lòng kiểm tra lại."
    return True, "OK (kiểm tra sơ bộ, không đảm bảo đây là ảnh X-quang phổi)"


def load_model(model_name="resnet50"):
    """Trả về (model, da_huan_luyen). Chưa có checkpoint thì dùng mô hình pretrained chưa huấn luyện,
    kết quả khi đó KHÔNG có ý nghĩa và app phải cảnh báo."""
    from src.common import load_model_or_fallback

    return load_model_or_fallback(model_name)


def predict(model, pil_image):
    from src.common import predict_pil

    return predict_pil(model, pil_image)
