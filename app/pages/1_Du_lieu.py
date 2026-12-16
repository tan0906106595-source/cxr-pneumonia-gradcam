"""NGƯỜI 1: trang "Dữ liệu" (xử lý mất cân bằng lớp). Đọc dữ liệu và file trong outputs/figures/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as cfg  # noqa: E402
from src import data_analysis as da  # noqa: E402

st.title("Dữ liệu và xử lý mất cân bằng lớp")
st.warning(cfg.DISCLAIMER_SHORT)


def show_figure(name, caption):
    p = cfg.FIG_DIR / name
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)
    else:
        st.info(f"Chưa có {name}. Chạy: python -m src.data_analysis --stats")


stats = da.dataset_stats()
if stats["n"].sum() == 0:
    st.info(f"Chưa tìm thấy dữ liệu tại {cfg.DATA_DIR}. Xem README.md.")
else:
    st.subheader("Số ảnh theo tập và lớp")
    st.dataframe(stats.pivot(index="split", columns="class", values="n"))
    ratio = da.imbalance_ratio(stats)
    if ratio:
        st.write(f"Tỉ lệ lớp đông nhất / ít nhất ở tập train: **{ratio:.2f}**")

show_figure("p1_phan_bo_lop.png", "Phân bố lớp theo tập")
show_figure("p1_anh_mau.png", "Ảnh mẫu mỗi lớp")

st.subheader("So sánh có và không xử lý mất cân bằng lớp")
csv = cfg.FIG_DIR / "p1_so_sanh_mat_can_bang.csv"
if csv.exists():
    st.dataframe(pd.read_csv(csv))
    show_figure("p1_so_sanh_mat_can_bang.png", "Ảnh hưởng của class weights (baseline_cnn)")
else:
    st.info("Chưa có kết quả so sánh. Chạy: python -m src.data_analysis --compare")
