"""Trang chính. Chạy:  streamlit run app/Home.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from src import config as cfg  # noqa: E402

st.set_page_config(page_title="X-quang phổi + Grad-CAM", layout="wide")
st.title("Hỗ trợ chẩn đoán ảnh X-quang phổi kèm giải thích Grad-CAM")
st.warning(cfg.DISCLAIMER_VN)
st.write("Chọn một trang ở thanh bên: Dữ liệu, Mô hình, Đánh giá, Giải thích Grad-CAM, Chẩn đoán, "
         "Giới hạn và rủi ro.")

st.subheader("Trạng thái hệ thống")
for name in cfg.SUPPORTED_MODELS:
    ok = cfg.ckpt_path(name).exists()
    st.write(f"- {name}: {'đã có checkpoint' if ok else 'chưa có checkpoint (app dùng mô hình chưa huấn luyện để chạy thử)'}")
st.write(f"- Thư mục dữ liệu: `{cfg.DATA_DIR}` ({'tìm thấy' if (cfg.DATA_DIR / 'test').is_dir() else 'KHÔNG tìm thấy'})")
