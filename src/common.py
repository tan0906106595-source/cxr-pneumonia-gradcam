"""Mã dùng chung do bước 0 tạo sẵn. KHÔNG ai sửa file này (cần sửa thì báo người 5).

Ai cũng được import để khỏi phải tự viết lại những phần nhàm chán, và để
mọi người dùng đúng cùng một cách chia dữ liệu, tiền xử lý, kiến trúc mô hình.

Kiểm tra nhanh môi trường và dữ liệu:  python -m src.common
"""
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from src import config as cfg


# ------------------------------------------------------------ Tiện ích
def set_seed(seed: int = cfg.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------- Dữ liệu
def get_transforms(train: bool):
    """Tiền xử lý theo hợp đồng: xám -> 3 kênh, resize 224, chuẩn hóa ImageNet.
    train=True thêm tăng cường dữ liệu nhẹ (không lật ảnh vì vị trí tim bị đảo)."""
    ops = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
    ]
    if train:
        ops += [
            transforms.RandomRotation(10),
            transforms.RandomAffine(0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(cfg.MEAN, cfg.STD)]
    return transforms.Compose(ops)


def _split_indices(targets):
    """Tách train/val 85/15 có phân tầng theo lớp, cố định bằng SEED."""
    idx = np.arange(len(targets))
    tr, va = train_test_split(
        idx, test_size=cfg.VAL_RATIO, random_state=cfg.SEED, stratify=np.asarray(targets)
    )
    return tr.tolist(), va.tolist()


def get_datasets():
    """Trả về (train_ds, val_ds, test_ds).
    - train/val: tách từ thư mục train gốc (thư mục val gốc bị bỏ qua vì quá nhỏ).
    - test: đúng thư mục test gốc, KHÔNG dùng để huấn luyện hay chỉnh mô hình."""
    train_aug = datasets.ImageFolder(cfg.DATA_DIR / "train", transform=get_transforms(True))
    train_eval = datasets.ImageFolder(cfg.DATA_DIR / "train", transform=get_transforms(False))
    test_ds = datasets.ImageFolder(cfg.DATA_DIR / "test", transform=get_transforms(False))
    for ds in (train_aug, test_ds):
        if ds.classes != cfg.CLASS_NAMES:
            raise ValueError(f"Thư mục lớp {ds.classes} khác quy ước {cfg.CLASS_NAMES}")
    tr_idx, va_idx = _split_indices(train_aug.targets)
    return Subset(train_aug, tr_idx), Subset(train_eval, va_idx), test_ds


def get_dataloaders(batch_size: int = 32, num_workers: int = 2):
    train_ds, val_ds, test_ds = get_datasets()
    g = torch.Generator()
    g.manual_seed(cfg.SEED)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size, shuffle=True, num_workers=num_workers,
                              generator=g, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader, test_loader


def get_class_weights() -> torch.Tensor:
    """Trọng số lớp (ngược tần suất) tính trên phần train, dùng cho weighted loss."""
    base = datasets.ImageFolder(cfg.DATA_DIR / "train")
    tr_idx, _ = _split_indices(base.targets)
    targets = np.asarray(base.targets)[tr_idx]
    counts = np.bincount(targets, minlength=cfg.NUM_CLASSES)
    return torch.tensor(counts.sum() / (cfg.NUM_CLASSES * counts), dtype=torch.float32)


# ------------------------------------------------------------- Mô hình
class BaselineCNN(nn.Module):
    """CNN nhỏ huấn luyện từ đầu, dùng làm mốc so sánh."""

    def __init__(self, num_classes: int = cfg.NUM_CLASSES):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Tạo mô hình theo hợp đồng: lớp cuối có 2 đầu ra.
    resnet50 -> model.fc ; densenet121 -> model.classifier ; baseline_cnn -> tự viết."""
    name = name.lower()
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(m.fc.in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, cfg.NUM_CLASSES),
        )
    elif name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, cfg.NUM_CLASSES)
    elif name == "baseline_cnn":
        m = BaselineCNN()
    else:
        raise ValueError(f"Mô hình '{name}' chưa hỗ trợ. Dùng một trong {cfg.SUPPORTED_MODELS}")
    return m


def save_checkpoint(model: nn.Module, name: str) -> None:
    cfg.ensure_dirs()
    torch.save(model.state_dict(), cfg.ckpt_path(name))


def load_checkpoint(name: str, device=None) -> nn.Module:
    device = device or get_device()
    path = cfg.ckpt_path(name)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có checkpoint: {path}")
    model = build_model(name, pretrained=False)
    state = torch.load(path, map_location=device)
    if isinstance(state, dict):
        state = state.get("model_state_dict", state.get("state_dict", state))
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


def load_model_or_fallback(name: str, device=None):
    """Trả về (model, da_huan_luyen).
    Chưa có checkpoint thì trả về mô hình pretrained với lớp cuối chưa huấn luyện,
    chỉ để chạy thử app hoặc Grad-CAM trong lúc chờ checkpoint thật."""
    device = device or get_device()
    try:
        return load_checkpoint(name, device), True
    except FileNotFoundError:
        try:
            m = build_model(name, pretrained=True)
        except Exception:  # không có mạng để tải trọng số pretrained
            m = build_model(name, pretrained=False)
        return m.to(device).eval(), False


@torch.no_grad()
def predict_pil(model: nn.Module, pil_image, device=None):
    """Dự đoán cho một ảnh PIL. Trả về (nhãn, {tên_lớp: xác suất})."""
    device = device or next(model.parameters()).device
    x = get_transforms(False)(pil_image.convert("L")).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    return cfg.CLASS_NAMES[int(probs.argmax())], {n: float(p) for n, p in zip(cfg.CLASS_NAMES, probs)}


# ------------------------------------------------------ Kiểm tra môi trường
def _check() -> None:
    print("Thiết bị:", get_device())
    print("DATA_DIR:", cfg.DATA_DIR)
    exts = (".jpeg", ".jpg", ".png")
    for split in ("train", "val", "test"):
        for c in cfg.CLASS_NAMES:
            p = cfg.DATA_DIR / split / c
            n = sum(1 for f in p.iterdir() if f.suffix.lower() in exts) if p.is_dir() else "KHÔNG THẤY THƯ MỤC"
            print(f"  {split}/{c}: {n}")
    train_ds, val_ds, test_ds = get_datasets()
    print("Sau khi tách (train / val / test):", len(train_ds), len(val_ds), len(test_ds))
    print("Class weights:", [round(w, 3) for w in get_class_weights().tolist()])


if __name__ == "__main__":
    _check()
