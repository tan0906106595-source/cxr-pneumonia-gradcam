"""NGƯỜI 3: đánh giá Accuracy, Sensitivity, Specificity, ROC-AUC và so sánh mô hình.

Chạy:  python -m src.evaluate --model resnet50      (hoặc --all cho mọi checkpoint đang có)
Giao ra:
- outputs/metrics_{model}.json  {"model","accuracy","sensitivity","specificity","auc","precision","f1",
                                 "confusion_matrix":[[tn,fp],[fn,tp]],"n_test","threshold"}
  (sensitivity chính là recall của lớp PNEUMONIA; giá trị không tính được ghi null)
- outputs/preds_{model}.csv     cột: path (tương đối so với thư mục dữ liệu), true, pred, prob_pneumonia
- outputs/figures/p3_confusion_{model}.png, p3_roc_{model}.png, p3_roc_so_sanh.png
Các hàm compute_metrics, threshold_table, compare_models không cần torch nên dùng được trong trang app.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src import config as cfg


# ------------------------------------------------------------ Chỉ số
def _div(a, b):
    return float(a) / float(b) if b else None


def compute_metrics(y_true, y_prob, threshold=cfg.THRESHOLD):
    """Tính các chỉ số cho lớp dương tính PNEUMONIA (nhãn 1)."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None
    return {
        "accuracy": _div(tp + tn, len(y_true)),
        "sensitivity": _div(tp, tp + fn),
        "specificity": _div(tn, tn + fp),
        "auc": auc,
        "precision": _div(tp, tp + fp),
        "f1": _div(2 * tp, 2 * tp + fp + fn),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "n_test": int(len(y_true)),
        "threshold": float(threshold),
    }


def threshold_table(y_true, y_prob, thresholds=None):
    """Bảng sensitivity/specificity/accuracy theo ngưỡng, để thảo luận đánh đổi và rủi ro bỏ sót ca bệnh."""
    thresholds = np.round(np.arange(0.1, 0.91, 0.1), 2) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        m = compute_metrics(y_true, y_prob, t)
        rows.append({"threshold": float(t), "accuracy": m["accuracy"], "sensitivity": m["sensitivity"],
                     "specificity": m["specificity"]})
    return pd.DataFrame(rows)


def threshold_table_from_preds(model_name):
    df = pd.read_csv(cfg.preds_path(model_name))
    return threshold_table(df["true"], df["prob_pneumonia"])


def compare_models():
    """Gom mọi outputs/metrics_*.json đang có thành một bảng, xếp theo AUC giảm dần."""
    rows = []
    for p in sorted(cfg.OUTPUT_DIR.glob("metrics_*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        rows.append({k: m.get(k) for k in ("model", "accuracy", "sensitivity", "specificity", "auc",
                                           "precision", "f1")})
    cols = ["model", "accuracy", "sensitivity", "specificity", "auc", "precision", "f1"]
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values("auc", ascending=False, na_position="last").reset_index(drop=True) if len(df) else df


# --------------------------------------------------------------- Hình
def plot_confusion(cm, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg.ensure_dirs()
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], cfg.CLASS_NAMES)
    ax.set_yticks([0, 1], cfg.CLASS_NAMES)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_title(f"Ma trận nhầm lẫn: {name}")
    fig.tight_layout()
    fig.savefig(cfg.FIG_DIR / f"p3_confusion_{name}.png", dpi=150)
    plt.close(fig)


def plot_roc(y_true, y_prob, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg.ensure_dirs()
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("1 - Specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title(f"ROC: {name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(cfg.FIG_DIR / f"p3_roc_{name}.png", dpi=150)
    plt.close(fig)


def plot_roc_all():
    """Vẽ ROC của mọi mô hình có file preds_*.csv lên một hình."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg.ensure_dirs()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    n = 0
    for p in sorted(cfg.OUTPUT_DIR.glob("preds_*.csv")):
        df = pd.read_csv(p)
        if df["true"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(df["true"], df["prob_pneumonia"])
        ax.plot(fpr, tpr, label=f"{p.stem[6:]} (AUC {roc_auc_score(df['true'], df['prob_pneumonia']):.3f})")
        n += 1
    if n:
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set_xlabel("1 - Specificity")
        ax.set_ylabel("Sensitivity")
        ax.set_title("So sánh ROC")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(cfg.FIG_DIR / "p3_roc_so_sanh.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------ Chạy mô hình
def _rel(path):
    """Đường dẫn tương đối so với thư mục dữ liệu để file preds dùng được trên máy khác."""
    try:
        return Path(path).relative_to(cfg.DATA_DIR).as_posix()
    except ValueError:
        return str(path)


def predict_loader(model, loader, device):
    """Trả về (nhãn thật, xác suất PNEUMONIA) theo đúng thứ tự của loader."""
    import torch

    model.eval()
    targets, probs = [], []
    with torch.no_grad():
        for x, y in loader:
            p = torch.softmax(model(x.to(device)), dim=1)[:, cfg.POSITIVE_CLASS]
            probs.extend(p.cpu().tolist())
            targets.extend(y.tolist())
    return np.array(targets), np.array(probs)


def evaluate_model_object(model, device=None, batch_size=32, num_workers=2):
    """Đánh giá một đối tượng mô hình trên tập test gốc. Trả về (metrics, y_true, y_prob, paths)."""
    from torch.utils.data import DataLoader

    from src.common import get_datasets, get_device

    device = device or get_device()
    model = model.to(device)
    _, _, test_ds = get_datasets()
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    y_true, y_prob = predict_loader(model, loader, device)
    paths = [_rel(p) for p, _ in test_ds.samples]
    return compute_metrics(y_true, y_prob), y_true, y_prob, paths


def evaluate(model_name, threshold=cfg.THRESHOLD):
    """Đánh giá checkpoint outputs/checkpoints/{model_name}.pth, ghi metrics, preds và hình."""
    from src.common import get_device, load_checkpoint

    device = get_device()
    model = load_checkpoint(model_name, device)
    metrics, y_true, y_prob, paths = evaluate_model_object(model, device)
    if threshold != cfg.THRESHOLD:
        metrics = compute_metrics(y_true, y_prob, threshold)
    metrics = {"model": model_name, **metrics}

    cfg.ensure_dirs()
    cfg.metrics_path(model_name).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"path": paths, "true": y_true, "pred": (y_prob >= threshold).astype(int),
                  "prob_pneumonia": y_prob}).to_csv(cfg.preds_path(model_name), index=False)
    plot_confusion(metrics["confusion_matrix"], model_name)
    plot_roc(y_true, y_prob, model_name)
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Đánh giá mô hình trên tập test")
    ap.add_argument("--model", choices=cfg.SUPPORTED_MODELS)
    ap.add_argument("--all", action="store_true", help="đánh giá mọi checkpoint đang có")
    a = ap.parse_args()
    names = [m for m in cfg.SUPPORTED_MODELS if cfg.ckpt_path(m).exists()] if a.all else [a.model]
    if not names or names == [None]:
        raise SystemExit("Chưa có checkpoint nào. Chạy huấn luyện trước, hoặc dùng --model.")
    for n in names:
        m = evaluate(n)
        print(n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != "confusion_matrix"})
    plot_roc_all()
    print(compare_models().to_string(index=False))


if __name__ == "__main__":
    main()
