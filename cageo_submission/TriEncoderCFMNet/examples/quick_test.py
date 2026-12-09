"""Synthetic end-to-end quick test for TriEncoderCFMNet.

Runs on CPU or GPU without requiring external datasets:
1. Verifies forward pass, TriCFMCompositeLoss backward pass, and Euler ODE flow
   sampling (K = 6 steps) on synthetic triple-stream tensors for both L4S (ctx_ch=6)
   and Bijie (ctx_ch=4) configurations.
2. Verifies pixel-level and image-level landslide presence metrics.
3. Runs a 1-epoch end-to-end training & evaluation smoke test using synthetic PNG
   files laid out in the Bijie directory structure inside a temporary folder.

Usage:
    python examples/quick_test.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch

# Allow execution directly from the repository root without prior pip install
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_architecture_cfm_landseg import TriEncoderCFMNet
from model_architecture_cfm_landseg.losses import TriCFMCompositeLoss
from model_architecture_cfm_landseg.data import (
    AugmentTripleStream,
    BijieTripleStreamDataset,
    build_bijie_split,
)
from model_architecture_cfm_landseg.training.train import train_loop
from model_architecture_cfm_landseg.utils import (
    image_level_metrics_from_logits,
    pixel_metrics_from_logits,
)


def _create_synthetic_bijie_tree(root: Path, n_pos: int = 4, n_neg: int = 4, size: int = 128) -> None:
    """Create a tiny synthetic Bijie-structured directory with PNG images, masks, and DEMs."""
    rng = np.random.default_rng(42)

    for folder in (
        root / "landslide" / "image",
        root / "landslide" / "mask",
        root / "landslide" / "dem",
        root / "non-landslide" / "image",
        root / "non-landslide" / "dem",
    ):
        folder.mkdir(parents=True, exist_ok=True)

    yy, xx = np.ogrid[:size, :size]
    center = size // 2
    radius = size // 5

    for idx in range(n_pos):
        stem = f"pos_{idx:03d}"
        rgb = rng.integers(40, 210, size=(size, size, 3), dtype=np.uint8)
        mask_arr = (((yy - center) ** 2 + (xx - center) ** 2) <= radius ** 2).astype(np.uint8) * 255
        dem_arr = (np.linspace(20, 220, size, dtype=np.float32)[:, None] * np.ones((1, size), dtype=np.float32)).astype(np.uint8)

        Image.fromarray(rgb, mode="RGB").save(root / "landslide" / "image" / f"{stem}.png")
        Image.fromarray(mask_arr, mode="L").save(root / "landslide" / "mask" / f"{stem}.png")
        Image.fromarray(dem_arr, mode="L").save(root / "landslide" / "dem" / f"{stem}.png")

    for idx in range(n_neg):
        stem = f"neg_{idx:03d}"
        rgb = rng.integers(30, 190, size=(size, size, 3), dtype=np.uint8)
        dem_arr = rng.integers(50, 150, size=(size, size), dtype=np.uint8)

        Image.fromarray(rgb, mode="RGB").save(root / "non-landslide" / "image" / f"{stem}.png")
        Image.fromarray(dem_arr, mode="L").save(root / "non-landslide" / "dem" / f"{stem}.png")


def test_tensor_forward_backward_and_metrics(device: torch.device) -> None:
    """Verify training/inference forward pass, composite loss backward, and metrics."""
    torch.manual_seed(0)

    for name, ctx_ch in (("Landslide4Sense-like (ctx_ch=6)", 6), ("Bijie-like (ctx_ch=4)", 4)):
        model = TriEncoderCFMNet(
            rgb_ch=3,
            dem_ch=1,
            ctx_ch=ctx_ch,
            pyramid_width=48,
            inference_flow_steps=6,
        ).to(device)
        criterion = TriCFMCompositeLoss(tversky_alpha=0.6, tversky_beta=0.4).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

        rgb = torch.rand(2, 3, 128, 128, device=device)
        dem = torch.rand(2, 1, 128, 128, device=device)
        ctx = torch.randn(2, ctx_ch, 128, 128, device=device)

        gt = torch.zeros(2, 1, 128, 128, device=device)
        gt[0, 0, 32:80, 40:88] = 1.0

        # Training forward + loss + backward
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_out = model(rgb, dem, ctx, gt_mask=gt)
        loss = criterion(train_out, gt, dem_chw=dem)
        assert torch.isfinite(loss), f"Non-finite loss on {name}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Evaluation forward (K = 6 Euler steps)
        model.eval()
        with torch.no_grad():
            eval_out = model(rgb, dem, ctx)
            logits = eval_out["logits_aux"]
            assert logits.shape == (2, 1, 128, 128), f"Unexpected shape: {logits.shape}"
            pix = pixel_metrics_from_logits(logits, gt, threshold=0.6)
            img = image_level_metrics_from_logits(logits, gt, prob_thr_for_instances=0.6)

        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"[PASS] {name} | params={n_params:,} | loss={loss.item():.4f} | "
            f"pix_f1={pix['f1']:.4f} | pix_iou={pix['iou']:.4f} | "
            f"img_auroc={img['auroc']:.4f}"
        )


def test_synthetic_dataset_pipeline(device: torch.device) -> None:
    """Verify build_bijie_split + BijieTripleStreamDataset + 1-epoch train_loop."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        data_root = tmp / "synthetic_bijie"
        out_dir = tmp / "smoke_run"
        _create_synthetic_bijie_tree(data_root, n_pos=5, n_neg=5, size=128)

        tr_raw, va_raw, te_raw = build_bijie_split(data_root, seed=42)
        assert len(tr_raw) == 6 and len(va_raw) == 2 and len(te_raw) == 2

        train_ds = BijieTripleStreamDataset(tr_raw, resize_to=128, transform=AugmentTripleStream())
        val_ds = BijieTripleStreamDataset(va_raw, resize_to=128)
        test_ds = BijieTripleStreamDataset(te_raw, resize_to=128)

        model = TriEncoderCFMNet(
            rgb_ch=3,
            dem_ch=1,
            ctx_ch=4,
            pyramid_width=24,  # Compact width for fast CPU smoke test
            inference_flow_steps=6,
        )

        train_loop(
            model=model,
            train_ds=train_ds,
            val_ds=val_ds,
            test_ds=test_ds,
            output_dir=out_dir,
            epochs=1,
            batch_size=2,
            lr=3e-4,
            num_workers=0,
            device_str=str(device),
        )

        best_ckpt = out_dir / "checkpoint" / "best.pt"
        epoch_csv = out_dir / "results" / "epoch_metrics.csv"
        test_csv = out_dir / "results" / "test_metrics.csv"
        final_csv = out_dir / "results" / "final_metrics.csv"
        assert best_ckpt.exists(), f"Expected checkpoint at {best_ckpt}"
        assert epoch_csv.exists(), f"Expected {epoch_csv}"
        assert test_csv.exists(), f"Expected {test_csv}"
        assert final_csv.exists(), f"Expected {final_csv}"
        print(f"[PASS] Synthetic 1-epoch train_loop completed | checkpoint={best_ckpt.name}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running TriEncoderCFMNet quick test on device: {device}")
    test_tensor_forward_backward_and_metrics(device)
    test_synthetic_dataset_pipeline(device)
    print("All TriEncoderCFMNet quick tests passed.")


if __name__ == "__main__":
    main()
