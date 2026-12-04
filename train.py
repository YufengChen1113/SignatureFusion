"""Training script for SignatureFusion on the MSRS dataset."""
from __future__ import annotations

import argparse
import hashlib
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from models import build_signature_fusion
from utils.dataset import PairedMSRSDataset, paired_names, seed_worker
from utils.losses import SignatureFusionLoss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_schedule_factor(step: int, total_steps: int, warmup_steps: int, power: float = 0.9) -> float:
    if step < warmup_steps:
        return float(step + 1) / max(1, warmup_steps)
    return max(0.0, 1.0 - (step - warmup_steps) / max(1, total_steps - warmup_steps)) ** power


def run_initial_calibration(model, vi_dir: Path, ir_dir: Path, names: list[str], crop_size: int, seed: int, count: int = 16) -> None:
    selected = sorted(names, key=lambda n: hashlib.sha256(f"{seed}|{n}".encode()).hexdigest())[:count]
    captures = {name: [] for name in model.signature_readouts()}
    handles = []
    for name, module in model.signature_readouts().items():
        handles.append(
            module.register_forward_pre_hook(
                lambda m, inp, k=name: captures[k].append((inp[0].detach().cpu(), [s.detach().cpu() for s in inp[1]]))
            )
        )
    device = next(model.parameters()).device
    model.set_readout_mode("raw").eval()
    try:
        with torch.no_grad():
            for name in selected:
                vi_np = np.array(Image.open(vi_dir / name).convert("RGB"), copy=True)
                ir_np = np.array(Image.open(ir_dir / name).convert("L"), copy=True)
                h, w = ir_np.shape
                rng = random.Random(hashlib.sha256(f"crop|{seed}|{name}".encode()).hexdigest())
                x0, y0 = rng.randint(0, w - crop_size), rng.randint(0, h - crop_size)
                vi_t = torch.from_numpy(vi_np[y0:y0 + crop_size, x0:x0 + crop_size]).permute(2, 0, 1)[None].float() / 255.0
                ir_t = torch.from_numpy(ir_np[y0:y0 + crop_size, x0:x0 + crop_size])[None, None].float() / 255.0
                model(vi_t.to(device), ir_t.to(device))
    finally:
        for h in handles:
            h.remove()
    model.calibrate(captures, target_kl=0.05, max_queries=128)
    model.set_readout_mode("full")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SignatureFusion on MSRS")
    parser.add_argument("--dataset", type=Path, required=True, help="MSRS root containing train/vi and train/ir")
    parser.add_argument("--backbone", type=Path, required=True, help="Pretrained DINOv3 ConvNeXt-L weights (.pth)")
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=352)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--freeze-epochs", type=int, default=10)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    vi_dir, ir_dir = args.dataset / "train" / "vi", args.dataset / "train" / "ir"
    names = paired_names(vi_dir, ir_dir)
    dataset = PairedMSRSDataset(vi_dir, ir_dir, names, train=True, crop_size=args.crop_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed),
    )

    model = build_signature_fusion(backbone_weights=args.backbone).to(device)
    groups = model.parameter_groups(fusion_lr=args.lr, backbone_lr=args.backbone_lr)
    for g in groups:
        g["initial_lr"] = g["lr"]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    criterion = SignatureFusionLoss().to(device)

    start_epoch, global_step = 1, 0
    if args.resume is not None:
        ckpt = torch.load(str(args.resume), map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
    else:
        run_initial_calibration(model, vi_dir, ir_dir, names, args.crop_size, args.seed)

    steps_per_epoch = math.ceil(len(loader) / args.accum_steps)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for epoch in range(start_epoch, args.epochs + 1):
        model.set_training_epoch(epoch, freeze_epochs=args.freeze_epochs)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        trainable = [p for p in model.parameters() if p.requires_grad]
        group_samples = 0
        epoch_loss = 0.0

        for idx, (vi, ir, batch_names) in enumerate(loader):
            if group_samples == 0:
                factor = lr_schedule_factor(global_step, total_steps, warmup_steps)
                for g in optimizer.param_groups:
                    g["lr"] = g["initial_lr"] * factor

            n = len(batch_names)
            vi, ir = vi.to(device, non_blocking=True), ir.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(vi, ir)
            loss, _ = criterion(tuple(t.float() for t in outputs), vi.float(), ir.float())
            (loss * n).backward()
            group_samples += n
            epoch_loss += float(loss.detach()) * n

            if (idx + 1) % args.accum_steps == 0 or (idx + 1) == len(loader):
                grads = [p for p in trainable if p.grad is not None]
                for p in grads:
                    p.grad.div_(group_samples)
                torch.nn.utils.clip_grad_norm_(grads, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                group_samples = 0
                global_step += 1

        mean_loss = epoch_loss / len(dataset)
        print(f"Epoch [{epoch:03d}/{args.epochs:03d}]  loss={mean_loss:.5f}  step={global_step}")
        state = {"epoch": epoch, "global_step": global_step, "model": model.state_dict(), "optimizer": optimizer.state_dict()}
        torch.save(state, args.output / "checkpoint_latest.pt")
        if epoch == args.epochs:
            torch.save(state, args.output / f"checkpoint_epoch_{epoch:03d}.pt")


if __name__ == "__main__":
    main()
