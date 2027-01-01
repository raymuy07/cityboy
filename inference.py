"""
The image model: two MobileNetV3-Small networks that judge a pre-alert map.

The live listener is in bot.py, and the rules applied on top of the model are in
alerts.py.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

BASE = Path(__file__).resolve().parent
WEIGHTS = {
    "v1": BASE / "model_weights.pth",
    "v3": BASE / "model_weights_v3.pth",
}
IMG_SIZE = 224
THRESHOLD = 0.5
V3_FLIP_THRESHOLD = 0.35

TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

_models: dict[str, nn.Module] = {}

BUILDERS: dict[str, callable] = {}


def _build_v1() -> nn.Module:
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 1)
    return model


def _build_v3() -> nn.Module:
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[0].in_features  # 576
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.4),
        nn.Linear(256, 1),
    )
    return model


BUILDERS = {"v1": _build_v1, "v3": _build_v3}


def load_model(version: str) -> nn.Module:
    model = BUILDERS[version]()
    model.load_state_dict(torch.load(WEIGHTS[version], map_location="cpu"))
    model.eval()
    return model


def get_model(version: str = "v1") -> nn.Module:
    if version not in _models:
        _models[version] = load_model(version)
    return _models[version]


def _infer(image_tensor: torch.Tensor, version: str) -> float:
    """Run a single model forward pass and return the sigmoid probability."""
    model = get_model(version)
    with torch.no_grad():
        logit = model(image_tensor).squeeze()
    return torch.sigmoid(logit).item()


def predict(image_path: str | Path) -> dict:
    """Two-layer conditional inference: V1 (gatekeeper) then V3 (validator).

    Returns a dict with ``is_tel_aviv`` (bool) and ``probability`` (0-100 %).
    """
    image = Image.open(image_path).convert("RGB")
    tensor = TRANSFORM(image).unsqueeze(0)

    v1_prob = _infer(tensor, "v1")

    if v1_prob < THRESHOLD:
        return {
            "probability": round(v1_prob * 100, 2),
            "is_tel_aviv": False,
            "layer": "v1",
        }

    v3_prob = _infer(tensor, "v3")

    if v3_prob > 0.62:
        v3_prob = min(v3_prob * 1.2, 1.0)

    if v3_prob >= THRESHOLD:
        return {
            "probability": round(v3_prob * 100, 2),
            "is_tel_aviv": True,
            "layer": "v3-agree",
        }

    if v3_prob < V3_FLIP_THRESHOLD:
        return {
            "probability": round(v3_prob * 100, 2),
            "is_tel_aviv": False,
            "layer": "v3-flip",
        }

    blended = 0.6 * v1_prob + 0.4 * v3_prob
    return {
        "probability": round(blended * 100, 2),
        "is_tel_aviv": True,
        "layer": "v3-uncertain",
    }


# ---------------------------------------------------------------------------
# Optional: OpenVINO for faster CPU inference on Intel NUC
# ---------------------------------------------------------------------------

def export_to_openvino(
    version: str = "v1",
    output_dir: Path = Path("openvino_model"),
) -> None:
    import openvino as ov

    model = load_model(version)
    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    ov_model = ov.convert_model(model, example_input=dummy_input)

    output_dir.mkdir(exist_ok=True)
    ov.save_model(ov_model, output_dir / "model.xml")
    print(f"OpenVINO IR saved to {output_dir.resolve()}")


def predict_openvino(
    image_path: str | Path,
    model_dir: Path = Path("openvino_model"),
) -> dict:
    import numpy as np
    import openvino as ov

    core = ov.Core()
    compiled = core.compile_model(model_dir / "model.xml", "CPU")
    infer_request = compiled.create_infer_request()

    image = Image.open(image_path).convert("RGB")
    tensor = TRANSFORM(image).unsqueeze(0).numpy()

    result = infer_request.infer({0: tensor})
    logit = list(result.values())[0].flatten()[0]

    prob = 1.0 / (1.0 + np.exp(-logit))
    return {
        "probability": round(float(prob) * 100, 2),
        "is_tel_aviv": float(prob) > THRESHOLD,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="CityBoy — image model")
    parser.add_argument("--listen", action="store_true", help="Start live Telegram listener (same as: python bot.py)")
    parser.add_argument("--predict", metavar="IMAGE", help="Run prediction on a single image")
    parser.add_argument("--v3", action="store_true", help="Use v3 model for OpenVINO export")
    parser.add_argument("--openvino", action="store_true", help="Use OpenVINO model")
    parser.add_argument("--export-openvino", action="store_true", help="Export to OpenVINO IR")
    args = parser.parse_args()

    version = "v3" if args.v3 else "v1"

    if args.export_openvino:
        export_to_openvino(version)
    elif args.listen:
        import bot
        bot.main()
    elif args.predict:
        if args.openvino:
            result = predict_openvino(args.predict)
        else:
            result = predict(args.predict)
        print(f"Probability: {result['probability']}%")
        print(f"Tel Aviv: {result['is_tel_aviv']}")
        print(f"Layer: {result.get('layer', 'openvino')}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
