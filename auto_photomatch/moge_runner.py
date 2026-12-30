"""Standalone CLI runner for MoGe inference.

Invoked as a subprocess by ``moge_backend.py`` when PyTorch/MoGe live in a
separate Python environment (e.g. conda/venv) outside Blender's bundled Python.

Usage:
    python moge_runner.py --image photo.jpg --output out.npz \
        --model Ruicheng/moge-vitl --device auto --resolution-level 9
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _load_rgb_image(path: str) -> np.ndarray:
    """Load RGB uint8 image via OpenCV or Pillow."""
    try:
        import cv2  # type: ignore

        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cv2.imread failed for: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        pass

    from PIL import Image  # type: ignore

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _load_moge_model(model_name: str, device):
    """Load MoGe v1, v2, or v3 strictly matching the model family.

    Avoids silently loading a v3 checkpoint into v2 (which uses strict=False
    and produces garbage geometry with random weights).
    """
    lower = model_name.lower()
    if "moge-3" in lower or "moge3" in lower:
        ver = "v3"
        try:
            mod = __import__("moge.model.v3", fromlist=["MoGeModel"])
        except Exception as exc:
            raise RuntimeError(
                f"MoGe-3 ('{model_name}') could not be imported on this system ({exc}).\n"
                "On Windows, MoGe-3's sparse-conv Triton kernels (flex_gemm) often fail to import.\n"
                "Please switch 'MoGe Model' in Preferences to 'MoGe-2 ViT-Large + Normals' "
                "(microsoft/moge-2-vitl-normal) or 'MoGe-1 ViT-Large' (Ruicheng/moge-vitl)."
            ) from exc
        model_cls = getattr(mod, "MoGeModel")
        return model_cls.from_pretrained(model_name).to(device).eval()

    if "moge-2" in lower or "moge2" in lower:
        ver = "v2"
        mod = __import__("moge.model.v2", fromlist=["MoGeModel"])
        model_cls = getattr(mod, "MoGeModel")
        print(f"[Auto PhotoMatch] Loading {model_name} with moge.model.{ver}")
        return model_cls.from_pretrained(model_name).to(device).eval()

    if "moge-vit" in lower or "moge-1" in lower or "moge1" in lower:
        ver = "v1"
        mod = __import__("moge.model.v1", fromlist=["MoGeModel"])
        model_cls = getattr(mod, "MoGeModel")
        print(f"[Auto PhotoMatch] Loading {model_name} with moge.model.{ver}")
        return model_cls.from_pretrained(model_name).to(device).eval()

    # Unknown custom checkpoint name: try v2 then v1
    last_err = None
    for ver in ("v2", "v1"):
        try:
            mod = __import__(f"moge.model.{ver}", fromlist=["MoGeModel"])
            model_cls = getattr(mod, "MoGeModel")
            print(f"[Auto PhotoMatch] Loading {model_name} with moge.model.{ver}")
            return model_cls.from_pretrained(model_name).to(device).eval()
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to load MoGe model '{model_name}': {last_err}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run MoGe monocular geometry inference.")
    parser.add_argument("--image", required=True, help="Path to input photo.")
    parser.add_argument("--output", required=True, help="Path to output .npz file.")
    parser.add_argument(
        "--model",
        default="Ruicheng/moge-vitl",
        help="HuggingFace model ID or local checkpoint path.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--resolution-level", type=int, default=9)
    parser.add_argument("--fov-x", type=float, default=None, help="Optional known horizontal FOV (deg).")
    args = parser.parse_args(argv)

    import torch  # type: ignore

    if args.device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(args.device)

    rgb = _load_rgb_image(args.image)
    tensor = torch.tensor(rgb / 255.0, dtype=torch.float32, device=dev).permute(2, 0, 1)

    model = _load_moge_model(args.model, dev)
    infer_kwargs = {"resolution_level": args.resolution_level}
    if args.fov_x is not None:
        infer_kwargs["fov_x"] = float(args.fov_x)

    with torch.inference_mode():
        try:
            output = model.infer(tensor, **infer_kwargs)
        except TypeError:
            # Older MoGe signatures may not accept resolution_level
            infer_kwargs.pop("resolution_level", None)
            output = model.infer(tensor, **infer_kwargs)

    arrays = {}
    for key in ("points", "depth", "mask", "intrinsics", "normal"):
        val = output.get(key) if isinstance(output, dict) else None
        if val is not None:
            arrays[key] = val.detach().cpu().numpy()

    if "points" not in arrays or "depth" not in arrays:
        raise RuntimeError(f"MoGe output missing required keys. Got: {list(arrays.keys())}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), **arrays)
    return 0


if __name__ == "__main__":
    sys.exit(main())
