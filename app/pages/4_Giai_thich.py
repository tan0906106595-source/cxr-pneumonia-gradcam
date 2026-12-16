"""NGƯỜI 4: trang "Giải thích Grad-CAM". Xem bản đồ nhiệt của ảnh tải lên hoặc ca tiêu biểu trong tập test."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from src import config as cfg  # noqa: E402

st.title("Giải thích bằng Grad-CAM")
st.warning(cfg.DISCLAIMER_SHORT)

try:
    from src import gradcam as gc
    from src.common import load_model_or_fallback
except ImportError as e:
    st.error(f"Thiếu thư viện: {e}. Chạy: pip install -r requirements.txt")
    st.stop()


@st.cache_resource
def get_model(name):
    return load_model_or_fallback(name)


c1, c2 = st.columns(2)
with c1:
    model_name = st.selectbox("Mô hình", list(cfg.SUPPORTED_MODELS))
with c2:
    method = st.selectbox("Phương pháp", list(gc.METHODS))
model, trained = get_model(model_name)
if not trained:
    st.warning("Chưa có checkpoint, đang dùng mô hình chưa huấn luyện: bản đồ nhiệt CHƯA có ý nghĩa.")

source = st.radio("Nguồn ảnh", ["Tải ảnh lên", "Ca tiêu biểu trong tập test"], horizontal=True)
img = None
if source == "Tải ảnh lên":
    f = st.file_uploader("Ảnh X-quang", type=["jpg", "jpeg", "png"])
    img = Image.open(f) if f else None
elif cfg.preds_path(model_name).exists():
    cases = gc.find_cases(model_name)
    case = st.selectbox("Nhóm ca", list(cases))
    df = cases[case]
    if len(df):
        i = st.number_input("Ca số", 1, len(df), 1)
        img = Image.open(gc.resolve_path(df.iloc[int(i) - 1]["path"]))
    else:
        st.info("Nhóm ca này không có ca nào.")
else:
    st.info(f"Chưa có {cfg.preds_path(model_name).name}. Chạy: python -m src.evaluate --model {model_name}")

if img is not None:
    res = gc.explain(model, model_name, img, method)
    a, b = st.columns(2)
    with a:
        st.image(img.convert("L"), caption="Ảnh gốc", use_container_width=True)
    with b:
        st.image(res["overlay"], caption=f"{method}: giải thích lớp {res['target_class']}", use_container_width=True)
    st.write(f"Dự đoán: **{res['pred']}**", {k: round(v, 3) for k, v in res["probs"].items()})
    st.caption("Vùng sáng cho thấy nơi mô hình chú ý, không chứng minh mô hình lập luận như bác sĩ.")

note = cfg.FIG_DIR / "p4_nhan_xet.md"
if note.exists():
    with st.expander("Nhận xét vùng mô hình chú ý"):
        st.markdown(note.read_text(encoding="utf-8"))
