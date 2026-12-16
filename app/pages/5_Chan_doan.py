"""NGƯỜI 5: trang "Chẩn đoán" (demo). Tải ảnh, xem nhãn dự đoán, xác suất và Grad-CAM. Chỉ phục vụ học tập."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from src import config as cfg  # noqa: E402
from src.inference import load_model, predict, validate_image  # noqa: E402

st.title("Thử dự đoán (chỉ phục vụ học tập)")
st.warning(cfg.DISCLAIMER_VN)
if not st.checkbox("Tôi hiểu đây là sản phẩm học tập, không dùng để chẩn đoán y khoa thực tế."):
    st.stop()


@st.cache_resource
def get_model(name):
    return load_model(name)


model_name = st.selectbox("Mô hình", list(cfg.SUPPORTED_MODELS))
model, trained = get_model(model_name)
if not trained:
    st.warning("Chưa có checkpoint, đang dùng mô hình chưa huấn luyện: kết quả dưới đây KHÔNG có ý nghĩa.")

f = st.file_uploader("Tải ảnh X-quang ngực (jpg, jpeg, png)", type=["jpg", "jpeg", "png"])
if f is None:
    st.stop()
img = Image.open(f)
ok, msg = validate_image(img)
if not ok:
    st.error(msg)
    st.stop()
st.caption(msg)

label, probs = predict(model, img)
c1, c2 = st.columns(2)
with c1:
    st.image(img.convert("L"), caption="Ảnh tải lên", use_container_width=True)
with c2:
    st.metric("Dự đoán của mô hình", label)
    st.bar_chart(pd.DataFrame({"Xác suất": probs}))
    st.caption("Đây là dự đoán của mô hình học máy, không phải chẩn đoán.")

try:
    from src.gradcam import explain

    res = explain(model, model_name, img)
    st.image(res["overlay"], caption="Grad-CAM: vùng mô hình chú ý khi dự đoán", width=380)
except Exception as e:  # Grad-CAM của người 4 chưa dùng được thì app vẫn chạy
    st.info(f"Chưa hiển thị được Grad-CAM ({type(e).__name__}).")
st.warning(cfg.DISCLAIMER_SHORT)
