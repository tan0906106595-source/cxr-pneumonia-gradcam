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

    import numpy as np

    p_pneu = float(res["probs"].get("PNEUMONIA", 0.0))
    h_raw = res.get("cam") if res.get("cam") is not None else res.get("heatmap")
    if h_raw is not None:
        h_map = np.asarray(h_raw, dtype=float)
    else:
        ov = np.asarray(res["overlay"], dtype=float)
        h_map = ov[..., 0] - ov[..., 2] if ov.ndim == 3 else ov

    if h_map.max() > h_map.min():
        h_map = (h_map - h_map.min()) / (h_map.max() - h_map.min())

    hot_mask = h_map >= 0.65
    h_rows, h_cols = np.where(hot_mask)
    if len(h_rows) > 0:
        y_center = h_rows.mean() / h_map.shape[0]
        x_center = h_cols.mean() / h_map.shape[1]
        hot_area = hot_mask.mean() * 100

        if y_center < 0.35:
            v_pos = "đỉnh phổi / vùng trên"
        elif y_center < 0.70:
            v_pos = "trung tâm / giữa hai trường phổi"
        else:
            v_pos = "đáy phổi / vùng gần vòm hoành"

        if x_center < 0.2 or x_center > 0.8 or y_center < 0.12 or y_center > 0.88:
            edge_note = "Cảnh báo: vùng chú ý hơi lệch sát viền/góc ảnh, cần kiểm tra xem có bám ký hiệu L/R hay thiết bị không."
        else:
            edge_note = "Vùng chú ý nằm gọn trong khung lồng ngực, không lệch ra viền ảnh."
    else:
        v_pos = "không xác định rõ"
        hot_area = 0.0
        edge_note = "Bản đồ nhiệt phân tán yếu, không có điểm tập trung nổi bật."

    if p_pneu >= 0.85:
        muc_do = f"**Dự đoán PNEUMONIA rất tự tin ({p_pneu*100:.1f}%)**"
    elif p_pneu >= 0.5:
        muc_do = f"**Dự đoán PNEUMONIA sát ngưỡng ({p_pneu*100:.1f}%)** — độ tin cậy vừa/thấp, nên đối chiếu thêm."
    elif p_pneu >= 0.15:
        muc_do = f"**Dự đoán NORMAL nhưng chưa thật chắc ({(1-p_pneu)*100:.1f}%)** — vẫn còn tín hiệu nghi ngờ nhẹ."
    else:
        muc_do = f"**Dự đoán NORMAL rất tự tin ({(1-p_pneu)*100:.1f}%)**"

    st.subheader("Nhận xét thực tế cho ảnh hiện tại")
    st.info(
        f"{muc_do}\n\n"
        f"- **Vị trí vùng nóng nhất:** tập trung tại **{v_pos}** (chiếm khoảng **{hot_area:.1f}%** diện tích ảnh).\n"
        f"- **Đánh giá không gian:** {edge_note}"
    )

import re

note = cfg.FIG_DIR / "p4_nhan_xet.md"
if note.exists():
    with st.expander("Nhận xét vùng mô hình chú ý (kèm ảnh trực tiếp)", expanded=True):
        st.caption("Chỉ dùng cho mục đích học tập. Không dùng để chẩn đoán y khoa thực tế.")
        lines = note.read_text(encoding="utf-8").splitlines()
        for line in lines:
            line = line.strip()
            if not line.startswith("|") or "---" in line:
                continue
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) < 6 or parts[0] in ("Nhóm ca", ""):
                continue

            nhom, raw_img, thật, du_doan, prob, nhan_xet = parts[:6]
            # Lấy đúng tên file .png từ ô Ảnh (bỏ dấu ` nếu có)
            m = re.search(r"([\w\-]+\.png)", raw_img)
            img_name = m.group(1) if m else raw_img.replace("`", "").strip()
            img_path = cfg.FIG_DIR / img_name

            c_img, c_info = st.columns([1.2, 2.2])
            with c_img:
                if img_path.exists():
                    st.image(str(img_path), caption=img_name, use_container_width=True)
                else:
                    st.info(f"Chưa có file ảnh: `{img_name}`")
            with c_info:
                st.markdown(
                    f"**Nhóm ca:** {nhom}  \n"
                    f"**Thực tế:** `{thật}` | **Dự đoán:** `{du_doan}` | **P(PNEUMONIA):** `{prob}`  \n"
                    f"**Nhận xét:** {nhan_xet}"
                )
            st.divider()
