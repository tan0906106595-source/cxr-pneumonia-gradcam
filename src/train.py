"""NGƯỜI 2: fine-tune CNN phân loại viêm phổi.

Chạy:  python -m src.train --model resnet50 --epochs 15
Mọi mô hình trong cfg.SUPPORTED_MODELS dùng chung hàm này (người 3 chạy cho densenet121 và baseline_cnn).

Giao ra:
- outputs/checkpoints/{tag}.pth   state_dict tốt nhất trên val (theo val_loss)
- outputs/history_{tag}.json      {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
- outputs/figures/p2_duong_cong_{tag}.png
Mất cân bằng lớp được xử lý bằng weighted loss (cfg trọng số từ common.get_class_weights).
"""
import argparse
import json

import torch
import torch.nn as nn
from tqdm import tqdm

from src import config as cfg
from src.common import build_model, get_class_weights, get_dataloaders, get_device, set_seed


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _run_epoch(model, loader, criterion, device, optimizer=None):
    """Chạy một epoch. Có optimizer thì huấn luyện, không thì chỉ đánh giá."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


def plot_history(history, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg.ensure_dirs()
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(epochs, history["train_loss"], label="train")
    ax[0].plot(epochs, history["val_loss"], label="val")
    ax[0].set_title("Loss")
    ax[1].plot(epochs, history["train_acc"], label="train")
    ax[1].plot(epochs, history["val_acc"], label="val")
    ax[1].set_title("Accuracy")
    for a in ax:
        a.set_xlabel("Epoch")
        a.legend()
    fig.suptitle(tag)
    fig.tight_layout()
    fig.savefig(cfg.FIG_DIR / f"p2_duong_cong_{tag}.png", dpi=150)
    plt.close(fig)


def train(model_name="resnet50", epochs=15, lr=None, batch_size=32, use_class_weights=True,
          patience=4, tag=None, num_workers=2, save=True):
    """Huấn luyện và trả về (model tốt nhất ở chế độ eval, history).
    tag: tên dùng khi lưu file (mặc định = model_name). save=False thì không ghi file (dùng cho thử nghiệm)."""
    tag = tag or model_name
    lr = lr or (1e-3 if model_name == "baseline_cnn" else 1e-4)
    set_seed()
    device = get_device()
    train_loader, val_loader, _ = get_dataloaders(batch_size, num_workers)

    model = build_model(model_name, pretrained=True).to(device)
    weights = get_class_weights().to(device) if use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_loss, best_state, bad_epochs = float("inf"), _cpu_state(model), 0

    for epoch in range(1, epochs + 1):
        tl, ta = _run_epoch(model, train_loader, criterion, device, optimizer)
        vl, va = _run_epoch(model, val_loader, criterion, device)
        scheduler.step(vl)
        for key, val in zip(history, (tl, vl, ta, va)):
            history[key].append(float(val))
        print(f"[{tag}] epoch {epoch}/{epochs}  train_loss={tl:.4f} acc={ta:.4f} | val_loss={vl:.4f} acc={va:.4f}")
        if vl < best_loss - 1e-4:
            best_loss, best_state, bad_epochs = vl, _cpu_state(model), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[{tag}] early stopping sau {epoch} epoch")
                break

    model.load_state_dict(best_state)
    if save:
        cfg.ensure_dirs()
        torch.save(best_state, cfg.ckpt_path(tag))
        cfg.history_path(tag).write_text(json.dumps(history, indent=2), encoding="utf-8")
        plot_history(history, tag)
        print(f"[{tag}] đã lưu {cfg.ckpt_path(tag)}")
    return model.eval(), history


def main():
    ap = argparse.ArgumentParser(description="Huấn luyện CNN phân loại viêm phổi")
    ap.add_argument("--model", default="resnet50", choices=cfg.SUPPORTED_MODELS)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-class-weights", action="store_true", help="tắt weighted loss (để so sánh)")
    a = ap.parse_args()
    train(a.model, a.epochs, a.lr, a.batch_size, not a.no_class_weights, a.patience, num_workers=a.workers)


if __name__ == "__main__":
    main()
