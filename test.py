from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from models import build_signature_fusion
from utils.dataset import IMAGE_SUFFIXES


def collect_pairs(visible: Path, infrared: Path) -> list[tuple[Path, Path]]:
    if visible.is_file() and infrared.is_file():
        return [(visible, infrared)]
    vi_map = {p.name: p for p in visible.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
    ir_map = {p.name: p for p in infrared.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
    return [(vi_map[n], ir_map[n]) for n in sorted(set(vi_map) & set(ir_map))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--visible", type=Path, required=True)
    parser.add_argument("--infrared", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    gray_dir, rgb_dir = args.output / "gray", args.output / "rgb"
    gray_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir.mkdir(parents=True, exist_ok=True)

    model = build_signature_fusion()
    ckpt = torch.load(str(args.checkpoint), map_location="cpu")
    model.load_state_dict(ckpt.get("model", ckpt), strict=True)
    model.eval().to(args.device)

    with torch.inference_mode():
        for vp, ip in collect_pairs(args.visible, args.infrared):
            rgb = Image.open(vp).convert("RGB")
            luma = Image.open(ip).convert("L")
            x = torch.from_numpy(np.array(rgb).transpose(2, 0, 1).copy())[None].to(args.device).float() / 255.0
            y = torch.from_numpy(np.array(luma))[None, None].to(args.device).float() / 255.0
            pred = model.forward_fused(x, y)[0, 0].float().cpu().numpy()
            out = np.rint(255.0 * np.clip(pred, 0.0, 1.0)).astype(np.uint8)
            ycbcr = np.array(rgb.convert("YCbCr"))
            ycbcr[:, :, 0] = out
            name = vp.stem + ".png"
            Image.fromarray(out).save(gray_dir / name)
            Image.fromarray(ycbcr, "YCbCr").convert("RGB").save(rgb_dir / name)


if __name__ == "__main__":
    main()
