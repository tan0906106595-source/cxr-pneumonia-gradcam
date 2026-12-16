"""NGƯỜI 3: trang "Đánh giá" (Accuracy, Sensitivity, Specificity, ROC-AUC). Đọc outputs/metrics_*.json, preds_*.csv."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from src import config as cfg  # noqa: E402
from src import evaluate as ev  # noqa: E402

st.title("Đánh giá mô hình")
st.warning(cfg.DISCLAIMER_SHORT)

df = ev.compare_models()
if df.empty:
    st.info("Chưa có kết quả. Chạy: python -m src.evaluate --all")
    st.stop()

st.subheader("So sánh các mô hình trên tập test")
st.dataframe(df)
st.caption("Sensitivity = tỉ lệ ca viêm phổi được phát hiện. Specificity = tỉ lệ ca bình thường được nhận đúng.")
roc = cfg.FIG_DIR / "p3_roc_so_sanh.png"
if roc.exists():
    st.image(str(roc), caption="ROC của các mô hình", width=520)

model = st.selectbox("Xem chi tiết mô hình", list(df["model"]))
c1, c2 = st.columns(2)
for col, fname in ((c1, f"p3_confusion_{model}.png"), (c2, f"p3_roc_{model}.png")):
    with col:
        p = cfg.FIG_DIR / fname
        if p.exists():
            st.image(str(p), use_container_width=True)

if cfg.preds_path(model).exists():
    st.subheader("Đổi ngưỡng quyết định: đánh đổi giữa Sensitivity và Specificity")
    st.dataframe(ev.threshold_table_from_preds(model))
    st.caption("Ngưỡng thấp phát hiện nhiều ca bệnh hơn nhưng báo nhầm nhiều hơn.")
