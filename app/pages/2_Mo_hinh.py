"""NGƯỜI 2: trang "Mô hình" (fine-tune CNN). Đọc outputs/history_*.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json  # noqa: E402

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as cfg  # noqa: E402

st.title("Mô hình CNN (fine-tune)")
st.warning(cfg.DISCLAIMER_SHORT)

files = sorted(cfg.OUTPUT_DIR.glob("history_*.json"))
if not files:
    st.info("Chưa có lịch sử huấn luyện. Chạy: python -m src.train --model resnet50")
for f in files:
    name = f.stem[len("history_"):]
    h = pd.DataFrame(json.loads(f.read_text(encoding="utf-8")))
    h.index = range(1, len(h) + 1)
    st.subheader(name)
    st.write(f"Checkpoint: {'có' if cfg.ckpt_path(name).exists() else 'chưa có'} | số epoch: {len(h)} | "
             f"val_loss thấp nhất: {h['val_loss'].min():.4f} | val_acc cao nhất: {h['val_acc'].max():.4f}")
    c1, c2 = st.columns(2)
    with c1:
        st.line_chart(h[["train_loss", "val_loss"]])
    with c2:
        st.line_chart(h[["train_acc", "val_acc"]])
