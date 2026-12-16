"""NGƯỜI 1: yêu cầu của đề "Xử lý mất cân bằng lớp" (kèm thống kê dữ liệu). Cũng là người tổng hợp báo cáo.

Chạy:
    python -m src.data_analysis --stats                  thống kê, hình phân bố lớp, ảnh mẫu, kiểm tra trùng bệnh nhân
    python -m src.data_analysis --compare --epochs 8     so sánh có/không class weights bằng baseline_cnn
Giao ra (outputs/figures/):
- p1_phan_bo_lop.png, p1_anh_mau.png
- p1_so_sanh_mat_can_bang.csv  (cột: variant, accuracy, sensitivity, specificity, auc) và p1_so_sanh_mat_can_bang.png
Mất cân bằng lớp được xử lý bằng weighted loss (src/common.get_class_weights, dùng trong src/train.py).
Phần so sánh dùng lại train() và evaluate_model_object() đã có, không ghi đè checkpoint của người khác.
"""
import argparse
import random
import re

import pandas as pd

from src import config as cfg

IMG_EXTS = (".jpeg", ".jpg", ".png")
# Giả định về tên file của bộ Kaggle (ví dụ person1_bacteria_1.jpeg, IM-0115-0001.jpeg).
# Nếu tên file không khớp, check_patient_overlap sẽ báo số file không nhận dạng được.
_PNEU = re.compile(r"person(\d+)_", re.I)
_NORM = re.compile(r"IM-(\d+)-", re.I)


def _images(folder):
    return [f for f in folder.iterdir() if f.suffix.lower() in IMG_EXTS] if folder.is_dir() else []


def dataset_stats():
    """Bảng số ảnh theo tập (train/val/test) và lớp, đọc thẳng từ thư mục dữ liệu gốc."""
    rows = [{"split": s, "class": c, "n": len(_images(cfg.DATA_DIR / s / c))}
            for s in ("train", "val", "test") for c in cfg.CLASS_NAMES]
    return pd.DataFrame(rows)


def imbalance_ratio(stats, split="train"):
    """Tỉ lệ lớp đông nhất / lớp ít nhất ở một tập. None nếu thiếu dữ liệu."""
    n = stats[stats["split"] == split]["n"]
    return float(n.max() / n.min()) if len(n) and n.min() > 0 else None


def patient_id(filename):
    m = _PNEU.search(filename)
    if m:
        return "P" + m.group(1)
    m = _NORM.search(filename)
    return "N" + m.group(1) if m else None


def check_patient_overlap():
    """Kiểm tra có bệnh nhân xuất hiện ở cả train và test không (dựa vào tên file)."""
    ids, unmatched = {}, 0
    for split in ("train", "test"):
        ids[split] = set()
        for c in cfg.CLASS_NAMES:
            for f in _images(cfg.DATA_DIR / split / c):
                pid = patient_id(f.name)
                if pid:
                    ids[split].add(pid)
                else:
                    unmatched += 1
    return {"train_patients": len(ids["train"]), "test_patients": len(ids["test"]),
            "overlap": len(ids["train"] & ids["test"]), "unmatched_files": unmatched}


def plot_class_distribution(stats=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg.ensure_dirs()
    stats = dataset_stats() if stats is None else stats
    pv = stats.pivot(index="split", columns="class", values="n").reindex(["train", "val", "test"])
    ax = pv.plot(kind="bar", figsize=(6, 4), rot=0)
    for c in ax.containers:
        ax.bar_label(c)
    ax.set_ylabel("Số ảnh")
    ax.set_title("Phân bố lớp theo tập")
    ax.figure.tight_layout()
    ax.figure.savefig(cfg.FIG_DIR / "p1_phan_bo_lop.png", dpi=150)
    plt.close(ax.figure)


def plot_sample_images(n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    cfg.ensure_dirs()
    rng = random.Random(cfg.SEED)
    fig, axes = plt.subplots(len(cfg.CLASS_NAMES), n, figsize=(3 * n, 3 * len(cfg.CLASS_NAMES)))
    for r, c in enumerate(cfg.CLASS_NAMES):
        files = sorted(_images(cfg.DATA_DIR / "train" / c))
        for j, f in enumerate(rng.sample(files, min(n, len(files)))):
            axes[r][j].imshow(Image.open(f).convert("L"), cmap="gray")
            axes[r][j].axis("off")
            if j == 0:
                axes[r][j].set_title(c, loc="left")
    fig.tight_layout()
    fig.savefig(cfg.FIG_DIR / "p1_anh_mau.png", dpi=150)
    plt.close(fig)


def compare_imbalance_handling(epochs=8, batch_size=32):
    """Huấn luyện baseline_cnn có và không có class weights, so sánh trên tập test."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.evaluate import evaluate_model_object
    from src.train import train

    cfg.ensure_dirs()
    rows = []
    for variant, use_weights in (("no_weight", False), ("class_weight", True)):
        model, _ = train("baseline_cnn", epochs=epochs, batch_size=batch_size,
                         use_class_weights=use_weights, tag=f"p1_baseline_{variant}", save=False)
        m, *_ = evaluate_model_object(model)
        rows.append({"variant": variant, **{k: m[k] for k in ("accuracy", "sensitivity", "specificity", "auc")}})
    df = pd.DataFrame(rows)
    df.to_csv(cfg.FIG_DIR / "p1_so_sanh_mat_can_bang.csv", index=False)
    ax = df.set_index("variant").plot(kind="bar", figsize=(7, 4), rot=0)
    ax.set_ylim(0, 1.05)
    ax.set_title("Ảnh hưởng của xử lý mất cân bằng lớp (baseline_cnn)")
    ax.figure.tight_layout()
    ax.figure.savefig(cfg.FIG_DIR / "p1_so_sanh_mat_can_bang.png", dpi=150)
    plt.close(ax.figure)
    return df


def main():
    ap = argparse.ArgumentParser(description="Phân tích dữ liệu và xử lý mất cân bằng lớp")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    if a.stats or not a.compare:
        s = dataset_stats()
        print(s.pivot(index="split", columns="class", values="n"))
        print("Tỉ lệ mất cân bằng (train):", imbalance_ratio(s))
        print("Kiểm tra trùng bệnh nhân:", check_patient_overlap())
        plot_class_distribution(s)
        plot_sample_images()
    if a.compare:
        print(compare_imbalance_handling(a.epochs).to_string(index=False))


if __name__ == "__main__":
    main()
