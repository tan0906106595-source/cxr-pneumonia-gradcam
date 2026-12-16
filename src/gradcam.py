"""NGƯỜI 4: sinh bản đồ nhiệt Grad-CAM và nhận xét vùng mô hình chú ý.

Chạy (sau khi người 3 đã chạy evaluate, để có outputs/preds_{model}.csv):
    python -m src.gradcam --model resnet50 --method gradcam --k 4
Giao ra:
- outputs/figures/p4_gradcam_{model}_{nhom_ca}_{i}.png  (ảnh gốc | chồng bản đồ nhiệt)
- outputs/figures/p4_nhan_xet.md  khung bảng nhận xét. NGƯỜI 4 ĐIỀN nhận xét vào cột cuối sau khi xem từng ảnh.

Hàm chính:
- explain(model, model_name, pil_image, method, target_class) -> dict(overlay, cam, pred, probs, target_class)
- generate_gradcam(model, model_name, pil_image, method) -> PIL.Image   (đúng hợp đồng của nhóm)
Theo README pytorch-grad-cam: resnet50 -> layer4[-1]; densenet -> features[-1]. Đã thử logic chọn lớp cho resnet50 và
densenet121 nhưng CHƯA chạy thật, cần chạy thử trên máy có PyTorch. Không bật aug_smooth vì thư viện dùng lật ngang
trong khi nhóm không lật ảnh khi huấn luyện.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import config as cfg

METHODS = ("gradcam", "gradcam++", "hirescam")


def get_target_layers(model, model_name):
    name = model_name.lower()
    if name == "resnet50":
        return [model.layer4[-1]]
    if name == "densenet121":
        return [model.features[-1]]
    if name == "baseline_cnn":
        return [model.features[-1][2]]  # ReLU của khối tích chập cuối, trước MaxPool
    raise ValueError(f"Chưa hỗ trợ lớp mục tiêu cho '{model_name}'")


def _prepare(pil_image):
    from src.common import get_transforms

    gray = pil_image.convert("L")
    x = get_transforms(False)(gray).unsqueeze(0)
    rgb = np.asarray(gray.resize((cfg.IMG_SIZE, cfg.IMG_SIZE)).convert("RGB"), dtype=np.float32) / 255.0
    return x, rgb


def explain(model, model_name, pil_image, method="gradcam", target_class=None):
    """Chạy dự đoán và Grad-CAM. target_class=None thì giải thích lớp mô hình dự đoán."""
    import torch
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, HiResCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    classes = {"gradcam": GradCAM, "gradcam++": GradCAMPlusPlus, "hirescam": HiResCAM}
    if method not in classes:
        raise ValueError(f"method phải là một trong {METHODS}")
    device = next(model.parameters()).device
    x, rgb = _prepare(pil_image)
    x = x.to(device)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    pred = int(probs.argmax())
    cls = pred if target_class is None else int(target_class)
    with classes[method](model=model, target_layers=get_target_layers(model, model_name)) as cam:
        cam_map = cam(input_tensor=x, targets=[ClassifierOutputTarget(cls)])[0]
    overlay = Image.fromarray(show_cam_on_image(rgb, cam_map, use_rgb=True))
    return {"overlay": overlay, "cam": cam_map, "pred": cfg.CLASS_NAMES[pred],
            "probs": {n: float(p) for n, p in zip(cfg.CLASS_NAMES, probs)},
            "target_class": cfg.CLASS_NAMES[cls]}


def generate_gradcam(model, model_name, pil_image, method="gradcam"):
    """Trả về ảnh PIL: ảnh gốc chồng bản đồ nhiệt của lớp được dự đoán."""
    return explain(model, model_name, pil_image, method)["overlay"]


# ------------------------------------------------------- Chọn ca để phân tích
def resolve_path(path):
    """preds_*.csv lưu đường dẫn tương đối so với thư mục dữ liệu."""
    p = Path(path)
    return p if p.is_absolute() else cfg.DATA_DIR / p


def find_cases(model_name, k=4):
    """Chọn ca từ outputs/preds_{model}.csv: đúng tự tin, bỏ sót (âm tính giả), báo nhầm (dương tính giả), sát ngưỡng."""
    df = pd.read_csv(cfg.preds_path(model_name))
    p = df["prob_pneumonia"]
    df = df.assign(correct=df["true"] == df["pred"], conf=np.where(df["pred"] == 1, p, 1 - p))
    return {
        "dung_tu_tin": df[df["correct"]].sort_values("conf", ascending=False).head(k),
        "bo_sot": df[(df["true"] == 1) & (df["pred"] == 0)].sort_values("prob_pneumonia").head(k),
        "bao_nham": df[(df["true"] == 0) & (df["pred"] == 1)].sort_values("prob_pneumonia", ascending=False).head(k),
        "sat_nguong": df.assign(d=(p - cfg.THRESHOLD).abs()).sort_values("d").head(k).drop(columns="d"),
    }


_CASE_TITLES = {
    "dung_tu_tin": "Dự đoán đúng và tự tin",
    "bo_sot": "Bỏ sót ca viêm phổi (âm tính giả)",
    "bao_nham": "Báo nhầm ca bình thường (dương tính giả)",
    "sat_nguong": "Sát ngưỡng quyết định",
}


def save_case_figures(model, model_name, cases, method="gradcam"):
    """Lưu ảnh (gốc | Grad-CAM) cho từng ca và trả về danh sách thông tin để viết nhận xét."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg.ensure_dirs()
    out = []
    for case, df in cases.items():
        for i, row in enumerate(df.itertuples(index=False), start=1):
            img = Image.open(resolve_path(row.path))
            res = explain(model, model_name, img, method)
            fig, ax = plt.subplots(1, 2, figsize=(8, 4))
            ax[0].imshow(img.convert("L"), cmap="gray")
            ax[0].set_title("Ảnh gốc")
            ax[1].imshow(res["overlay"])
            ax[1].set_title(f"{method}: dự đoán {res['pred']}")
            for a in ax:
                a.axis("off")
            fig.suptitle(f"{case} #{i} | thật: {cfg.CLASS_NAMES[int(row.true)]} | "
                         f"P(PNEUMONIA)={row.prob_pneumonia:.2f}", fontsize=10)
            fig.tight_layout()
            name = f"p4_gradcam_{model_name}_{case}_{i}.png"
            fig.savefig(cfg.FIG_DIR / name, dpi=150)
            plt.close(fig)
            out.append({"case": case, "file": name, "true": cfg.CLASS_NAMES[int(row.true)],
                        "pred": res["pred"], "prob": float(row.prob_pneumonia)})
    return out


def write_comment_template(rows, model_name, method):
    """Ghi khung bảng nhận xét. Người 4 điền cột cuối sau khi xem từng ảnh."""
    lines = [f"# Nhận xét vùng mô hình chú ý ({model_name}, {method})", "",
             "> Chỉ dùng cho mục đích học tập. Không dùng để chẩn đoán y khoa thực tế.", "",
             "Khi nhận xét, trả lời: vùng sáng có nằm trong nhu mô phổi không? Có nhìn vào chữ, ký hiệu L/R, thiết bị, "
             "viền ảnh không? Với ca sai, vùng sáng có giải thích được vì sao sai không?", "",
             "| Nhóm ca | Ảnh | Thật | Dự đoán | P(PNEUMONIA) | Nhận xét |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {_CASE_TITLES[r['case']]} | ![]({r['file']}) | {r['true']} | {r['pred']} | "
                     f"{r['prob']:.2f} | _điền nhận xét_ |")
    (cfg.FIG_DIR / "p4_nhan_xet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Sinh ảnh Grad-CAM cho các ca tiêu biểu")
    ap.add_argument("--model", default="resnet50", choices=cfg.SUPPORTED_MODELS)
    ap.add_argument("--method", default="gradcam", choices=METHODS)
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    from src.common import load_checkpoint

    if not cfg.preds_path(a.model).exists():
        raise SystemExit(f"Chưa có {cfg.preds_path(a.model)}. Chạy: python -m src.evaluate --model {a.model}")
    model = load_checkpoint(a.model)
    rows = save_case_figures(model, a.model, find_cases(a.model, a.k), a.method)
    write_comment_template(rows, a.model, a.method)
    print(f"Đã tạo {len(rows)} ảnh và khung nhận xét trong {cfg.FIG_DIR}")


if __name__ == "__main__":
    main()
