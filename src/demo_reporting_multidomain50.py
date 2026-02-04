# src/demo_reporting_multidomain50.py

import argparse
from pathlib import Path

from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as T

from reporting import TriageInput, compute_triage_level, build_structured_report
from uncertainty_utils import predictive_entropy

# Paths (adapt these if needed)
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
MODELS_DIR = ROOT / "models"
CKPT_MULTI50_CAL = MODELS_DIR / "autoscanai_resnet50_multidomain_aug_ft_calibrated.pth"

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

IMG_SIZE = 224

preprocess = T.Compose(
    [
        T.Grayscale(),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ]
)


def build_resnet50_gray4() -> nn.Module:
    from torchvision.models import resnet50

    m = resnet50(weights=None)
    # 1-channel input
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_multidomain50_calibrated():
    ckpt = torch.load(CKPT_MULTI50_CAL, map_location="cpu")
    state = ckpt["state_dict"]
    T_cal = float(ckpt.get("temperature", 1.0))

    model = build_resnet50_gray4()
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()

    return model, T_cal


@torch.no_grad()
def predict_with_uncertainty(model, T_cal, img_path: Path):
    img = Image.open(img_path).convert("L")
    x = preprocess(img).unsqueeze(0).to(DEVICE)  # [1,1,H,W]

    logits = model(x)
    probs = torch.softmax(logits / T_cal, dim=1)[0]  # [4]
    ent = float(predictive_entropy(probs.unsqueeze(0)))

    pred_idx = int(probs.argmax().item())
    pred_name = CLASS_NAMES[pred_idx]
    conf = float(probs[pred_idx].item())

    return img, pred_name, pred_idx, conf, ent, probs.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(
        description="Demo: triage + auto-report with multidomain ResNet50"
    )
    parser.add_argument("image_path", type=str, help="Path to MRI slice (jpg/png)")
    parser.add_argument(
        "--motion",
        action="store_true",
        help="Flag to indicate motion artefact is suspected (for demo).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="BT-MRI",
        help="Optional: dataset/source label for the report.",
    )
    args = parser.parse_args()

    img_path = Path(args.image_path)
    if not img_path.is_file():
        print(f"[ERROR] Image not found: {img_path}")
        return

    print(f"Device: {DEVICE}")
    print(
        "\nRunning triage + reporting (multi-domain ResNet50) on:\n"
        f"  {img_path}\n"
    )

    model, T_cal = load_multidomain50_calibrated()
    print(
        f"Loaded multi-domain ResNet50 from {CKPT_MULTI50_CAL}\n"
        f"  Temperature T = {T_cal:.4f}"
    )

    img, pred_name, pred_idx, conf, ent, probs = predict_with_uncertainty(
        model, T_cal, img_path
    )

    print("\n=== Prediction with uncertainty ===")
    print(f"  class      : {pred_name} (idx={pred_idx})")
    print(f"  confidence : {conf:.3f}")
    print(f"  entropy    : {ent:.3f}")
    print(f"  probs      : [{', '.join(f'{p:.3f}' for p in probs)}]")

    # ---- Triage + report ----
    triage_in = TriageInput(
        tumor_type=pred_name,
        prob=conf,
        entropy=ent,
        motion_flag=args.motion,
        source=args.source,
    )
    triage_level = compute_triage_level(triage_in)
    report = build_structured_report(triage_in, triage_level)

    print("\n=== Auto-generated report (research, not a diagnosis) ===")
    print(f"[Triage level] {report['triage_level'].upper()}")
    print("\n[Findings]\n" + report["findings"])
    print("\n[Impression]\n" + report["impression"])
    print("\n[Recommendation]\n" + report["recommendation"])
    print("\nDone.")


if __name__ == "__main__":
    main()