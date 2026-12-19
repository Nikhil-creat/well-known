"""CNN image analysis. Uses pretrained MobileNetV3 if PyTorch is installed, else a NumPy conv fallback."""
import io
import numpy as np
from PIL import Image

_model = None
_weights = None


def _load_torch():
    global _model, _weights
    if _model is not None:
        return True
    try:
        import torch  # noqa
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        _weights = MobileNet_V3_Small_Weights.DEFAULT
        _model = mobilenet_v3_small(weights=_weights).eval()
        return True
    except Exception:
        return False


def _numpy_cnn(img: Image.Image):
    g = np.asarray(img.convert("L").resize((128, 128)), dtype=np.float32) / 255.0
    kernels = {
        "vertical edges": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32),
        "horizontal edges": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32),
        "blur/smooth": np.ones((3, 3), np.float32) / 9,
    }
    feats = {}
    for name, k in kernels.items():
        h, w = g.shape
        out = np.zeros((h - 2, w - 2), np.float32)
        for i in range(3):
            for j in range(3):
                out += k[i, j] * g[i:h - 2 + i, j:w - 2 + j]
        out = np.maximum(out, 0)                      # ReLU
        pooled = out[: (h - 2) // 2 * 2, : (w - 2) // 2 * 2]
        pooled = pooled.reshape(pooled.shape[0] // 2, 2, pooled.shape[1] // 2, 2).max((1, 3))  # max-pool
        feats[name] = float(pooled.mean())
    rgb = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.float32)
    mean = rgb.mean((0, 1))
    dominant = ["red", "green", "blue"][int(mean.argmax())]
    total = sum(feats.values()) or 1
    return {
        "engine": "numpy-conv (install requirements-cnn.txt for MobileNetV3)",
        "predictions": [{"label": k, "score": round(v / total, 4)} for k, v in sorted(feats.items(), key=lambda x: -x[1])],
        "stats": {"brightness": round(float(g.mean()), 3), "contrast": round(float(g.std()), 3),
                  "dominant_channel": dominant},
    }


def analyze(data: bytes):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    if _load_torch():
        import torch
        x = _weights.transforms()(img).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(_model(x)[0], 0)
        top = torch.topk(p, 5)
        cats = _weights.meta["categories"]
        return {"engine": "torchvision MobileNetV3-Small (ImageNet)",
                "predictions": [{"label": cats[i], "score": round(float(s), 4)}
                                for s, i in zip(top.values, top.indices)],
                "stats": {"size": list(img.size)}}
    return _numpy_cnn(img)
