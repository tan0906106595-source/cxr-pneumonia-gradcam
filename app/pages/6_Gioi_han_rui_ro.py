"""NGƯỜI 5: trang "Giới hạn và rủi ro". Đọc docs/GIOI_HAN_RUI_RO.md để hiển thị."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from src import config as cfg  # noqa: E402

st.title("Giới hạn và rủi ro khi dùng trong y tế")
st.warning(cfg.DISCLAIMER_SHORT)
path = cfg.ROOT / "docs" / "GIOI_HAN_RUI_RO.md"
if path.exists():
    st.markdown(path.read_text(encoding="utf-8"))
else:
    st.info("Chưa có docs/GIOI_HAN_RUI_RO.md.")
