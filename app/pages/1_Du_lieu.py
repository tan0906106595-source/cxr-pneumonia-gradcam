import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st
from src import config as cfg

st.title("Dữ liệu và xử lý mất cân bằng lớp")
st.warning(cfg.DISCLAIMER_SHORT)

# 1. Bảng thống kê dữ liệu (ưu tiên đọc từ CSV trên repo, nếu không có thì hiện bảng cố định đã xác nhận)
st.subheader("1. Thống kê số lượng ảnh theo tập và lớp")
stats_csv = cfg.OUTPUT_DIR / "p1_thong_ke_du_lieu.csv"
if stats_csv.exists():
    df_stats = pd.read_csv(stats_csv)
    st.dataframe(df_stats, use_container_width=True, hide_index=True)
else:
    df_stats = pd.DataFrame([
        {"Tập dữ liệu": "train", "Lớp": "NORMAL", "Số lượng ảnh": 1080, "Tỷ lệ (%)": 25.79},
        {"Tập dữ liệu": "train", "Lớp": "PNEUMONIA", "Số lượng ảnh": 3107, "Tỷ lệ (%)": 74.21},
        {"Tập dữ liệu": "validation", "Lớp": "NORMAL", "Số lượng ảnh": 269, "Tỷ lệ (%)": 25.74},
        {"Tập dữ liệu": "validation", "Lớp": "PNEUMONIA", "Số lượng ảnh": 776, "Tỷ lệ (%)": 74.26},
        {"Tập dữ liệu": "test", "Lớp": "NORMAL", "Số lượng ảnh": 234, "Tỷ lệ (%)": 37.50},
        {"Tập dữ liệu": "test", "Lớp": "PNEUMONIA", "Số lượng ảnh": 390, "Tỷ lệ (%)": 62.50},
    ])
    st.dataframe(df_stats, use_container_width=True, hide_index=True)
    st.caption("Nguồn: Bộ dữ liệu Chest X-Ray Pneumonia (Kaggle / Hugging Face mmenendezg/pneumonia_x_ray, tổng 5.856 ảnh).")

# 2. Biểu đồ phân bố lớp
st.subheader("2. Phân bố lớp trong tập huấn luyện")
fig_dist = cfg.FIG_DIR / "p1_phan_bo_lop.png"
if fig_dist.exists():
    st.image(str(fig_dist), caption="Phân bố lớp NORMAL vs PNEUMONIA trong tập huấn luyện", use_container_width=True)
else:
    st.info("Tỷ lệ mất cân bằng ở tập huấn luyện: PNEUMONIA chiếm 74,21% (3.107 ảnh), gấp ~2,88 lần NORMAL chiếm 25,79% (1.080 ảnh).")

# 3. Ảnh mẫu (chỉ hiện nếu có file p1_anh_mau.png)
fig_sample = cfg.FIG_DIR / "p1_anh_mau.png"
if fig_sample.exists():
    st.subheader("3. Ảnh X-quang mẫu từ tập dữ liệu")
    st.image(str(fig_sample), caption="Một số ảnh mẫu thuộc lớp NORMAL và PNEUMONIA", use_container_width=True)

# 4. So sánh có và không xử lý mất cân bằng lớp
st.subheader("So sánh có và không xử lý mất cân bằng lớp (Class Weight)")
comp_csv = cfg.OUTPUT_DIR / "p1_so_sanh_mat_can_bang.csv"
if comp_csv.exists():
    df_comp = pd.read_csv(comp_csv)
    st.dataframe(df_comp, use_container_width=True, hide_index=True)
else:
    df_comp = pd.DataFrame([
        {"Phương pháp": "Không xử lý mất cân bằng", "Accuracy": 0.8317, "Sensitivity": 0.9821, "Specificity": 0.5812, "ROC-AUC": 0.9291},
        {"Phương pháp": "Có trọng số lớp (Class Weight)", "Accuracy": 0.8558, "Sensitivity": 0.9385, "Specificity": 0.7179, "ROC-AUC": 0.9325},
    ])
    st.dataframe(df_comp, use_container_width=True, hide_index=True)
    st.caption(
        "Thực nghiệm trên mô hình đối chứng baseline_cnn (tập test 624 ảnh). "
        "Class Weight giúp tăng mạnh Specificity (từ 0.5812 lên 0.7179) và Accuracy (từ 0.8317 lên 0.8558), "
        "cân bằng tốt hơn giữa bỏ sót ca bệnh và báo nhầm ca bình thường."
    )

# 5. Ma trận nhầm lẫn & ROC của Phần 1 (nếu có file ảnh)
c1, c2 = st.columns(2)
fig_cm = cfg.FIG_DIR / "p1_confusion_matrices.png"
fig_roc = cfg.FIG_DIR / "p1_roc.png"
if fig_cm.exists():
    with c1:
        st.image(str(fig_cm), caption="Ma trận nhầm lẫn: Không xử lý vs Class Weight", use_container_width=True)
if fig_roc.exists():
    with c2:
        st.image(str(fig_roc), caption="Đường cong ROC: Không xử lý vs Class Weight", use_container_width=True)
    st.info("Chưa có kết quả so sánh. Chạy: python -m src.data_analysis --compare")
