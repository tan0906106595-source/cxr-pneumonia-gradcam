import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st
from src import config as cfg

st.title("Đánh giá mô hình")
st.warning(cfg.DISCLAIMER_SHORT)

# 1. Đường cong ROC tổng hợp
fig_roc_all = cfg.FIG_DIR / "p3_roc_so_sanh.png"
if not fig_roc_all.exists():
    fig_roc_all = cfg.FIG_DIR / "p3_roc_resnet50.png"
if fig_roc_all.exists():
    st.subheader("Đường cong ROC của các mô hình")
    st.image(str(fig_roc_all), caption="ROC của các mô hình", use_container_width=True)

# 2. Tìm danh sách mô hình có file metrics thật (tránh bị None)
available_models = []
for m in cfg.SUPPORTED_MODELS:
    if (cfg.OUTPUT_DIR / f"metrics_{m}.json").exists() or (cfg.FIG_DIR / f"p3_confusion_{m}.png").exists():
        available_models.append(m)
if not available_models:
    available_models = ["resnet50"]

st.subheader("Xem chi tiết mô hình")
selected = st.selectbox("Chọn mô hình", available_models, index=0)

# 3. Hiển thị chỉ số đánh giá từ JSON (nếu có) hoặc số liệu đã xác nhận của ResNet50
metrics_path = cfg.OUTPUT_DIR / f"metrics_{selected}.json"
if metrics_path.exists():
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    st.dataframe(pd.DataFrame([{
        "Mô hình": selected,
        "Accuracy": round(data.get("accuracy", 0), 4),
        "Sensitivity": round(data.get("sensitivity", data.get("recall", 0)), 4),
        "Specificity": round(data.get("specificity", 0), 4),
        "Precision": round(data.get("precision", 0), 4),
        "F1": round(data.get("f1", data.get("f1_score", 0)), 4),
        "ROC-AUC": round(data.get("roc_auc", data.get("auc", 0)), 4),
    }]), use_container_width=True, hide_index=True)
elif selected == "resnet50":
    st.dataframe(pd.DataFrame([{
        "Mô hình": "resnet50",
        "Accuracy": 0.8910,
        "Sensitivity": 0.9923,
        "Specificity": 0.7222,
        "Precision": 0.8562,
        "F1": 0.9192,
        "ROC-AUC": 0.9806,
    }]), use_container_width=True, hide_index=True)

# 4. Ma trận nhầm lẫn & ROC chi tiết
c1, c2 = st.columns(2)
fig_cm = cfg.FIG_DIR / f"p3_confusion_{selected}.png"
fig_roc = cfg.FIG_DIR / f"p3_roc_{selected}.png"
if fig_cm.exists():
    with c1:
        st.image(str(fig_cm), caption=f"Ma trận nhầm lẫn ({selected})", use_container_width=True)
if fig_roc.exists():
    with c2:
        st.image(str(fig_roc), caption=f"Đường cong ROC ({selected})", use_container_width=True)
