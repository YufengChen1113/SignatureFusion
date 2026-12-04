from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def paired_names(vi_dir: str | Path, ir_dir: str | Path) -> list[str]:
    vi_dir, ir_dir = Path(vi_dir), Path(ir_dir)
    vi = {p.name for p in vi_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
    ir = {p.name for p in ir_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
    names = sorted(vi & ir)
    if not names:
        raise RuntimeError(f"No paired VIS/IR images found in {vi_dir} and {ir_dir}")
    return names


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.array(img, copy=True)
    if arr.ndim == 2:
        return torch.from_numpy(arr)[None].float() / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().float() / 255.0


class PairedMSRSDataset(Dataset):
    """Aligned visible and infrared image dataset with random crop, flip, and 90-degree rotation."""

    def __init__(
        self,
        vi_dir: str | Path,
        ir_dir: str | Path,
        names: list[str] | None = None,
        train: bool = False,
        crop_size: int = 352,
    ) -> None:
        self.vi_dir = Path(vi_dir)
        self.ir_dir = Path(ir_dir)
        self.names = paired_names(self.vi_dir, self.ir_dir) if names is None else list(names)
        self.train = bool(train)
        self.crop_size = int(crop_size)

    def __len__(self) -> int:
        return len(self.names)

    def _augment(self, vi: Image.Image, ir: Image.Image) -> tuple[Image.Image, Image.Image]:
        crop = self.crop_size
        width, height = vi.size
        if width < crop or height < crop:
            scale = max(crop / width, crop / height)
            new_size = (int(round(width * scale)), int(round(height * scale)))
            vi = vi.resize(new_size, Image.BILINEAR)
            ir = ir.resize(new_size, Image.BILINEAR)
            width, height = vi.size
        if random.random() < 0.5:
            vi = vi.transpose(Image.FLIP_LEFT_RIGHT)
            ir = ir.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            vi = vi.transpose(Image.FLIP_TOP_BOTTOM)
            ir = ir.transpose(Image.FLIP_TOP_BOTTOM)
        turns = random.randint(0, 3)
        if turns == 1:
            vi, ir = vi.transpose(Image.ROTATE_90), ir.transpose(Image.ROTATE_90)
        elif turns == 2:
            vi, ir = vi.transpose(Image.ROTATE_180), ir.transpose(Image.ROTATE_180)
        elif turns == 3:
            vi, ir = vi.transpose(Image.ROTATE_270), ir.transpose(Image.ROTATE_270)
        width, height = vi.size
        top = random.randint(0, height - crop)
        left = random.randint(0, width - crop)
        box = (left, top, left + crop, top + crop)
        return vi.crop(box), ir.crop(box)

    def __getitem__(self, index: int):
        name = self.names[index]
        vi = Image.open(self.vi_dir / name).convert("RGB")
        ir = Image.open(self.ir_dir / name).convert("L")
        if vi.size != ir.size:
            raise ValueError(f"Mismatched image sizes for {name}")
        if self.train:
            vi, ir = self._augment(vi, ir)
        return _pil_to_tensor(vi), _pil_to_tensor(ir), name


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
