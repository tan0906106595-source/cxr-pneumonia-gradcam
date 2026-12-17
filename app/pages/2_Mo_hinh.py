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
    raw = json.loads(f.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        list_data = {k: v for k, v in raw.items() if isinstance(v, list)}
        h = pd.DataFrame(list_data) if list_data else pd.DataFrame()
    else:
        h = pd.DataFrame(raw)
    if h.empty:
        continue
    h.index = range(1, len(h) + 1)
    st.subheader(name)
    val_loss_str = f"{h['val_loss'].min():.4f}" if "val_loss" in h else "N/A"
    val_acc_str = f"{h['val_acc'].max():.4f}" if "val_acc" in h else "N/A"
    st.write(
        f"Checkpoint: {'có' if cfg.ckpt_path(name).exists() else 'chưa có'} | số epoch: {len(h)} | "
        f"val_loss thấp nhất: {val_loss_str} | val_acc cao nhất: {val_acc_str}"
    )
    c1, c2 = st.columns(2)
    with c1:
        loss_cols = [c for c in ["train_loss", "val_loss"] if c in h]
        if loss_cols:
            st.line_chart(h[loss_cols])
    with c2:
        acc_cols = [c for c in ["train_acc", "val_acc"] if c in h]
        if acc_cols:
            st.line_chart(h[acc_cols])
            
