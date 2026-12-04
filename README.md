# SignatureFusion

PyTorch implementation of **SignatureFusion**.

## Requirements

```bash
pip install -r requirements.txt
```

## Training

Place paired training images under `MSRS/train/vi` and `MSRS/train/ir`:

```bash
python train.py --dataset data/MSRS --backbone weights/dinov3_convnext_large_pretrain_from_timm.pth --output checkpoints
```

## Testing

```bash
python test.py --checkpoint checkpoints/checkpoint_epoch_100.pt --visible data/MSRS/test/vi --infrared data/MSRS/test/ir --output results
```
