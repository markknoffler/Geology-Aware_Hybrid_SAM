#!/usr/bin/env python3
"""
Export qualitative segmentation samples: RGB image + GT mask + predicted mask.

Uses TriEncoderCFMNet checkpoints (default: runs/*/tri_encoder_cfm_v2/checkpoint/best.pt).

Three folders, 11 samples each (default):
  bijie_landslide/       — Bijie landslide/ tiles (GT masks present)
  bijie_non_landslide/   — Bijie non-landslide/ tiles (GT = empty)
  landslide4sense/       — Landslide4Sense TrainData H5 tiles

Per sample (same stem):
  {stem}_image.png
  {stem}_mask_gt.png
  {stem}_mask_pred.png
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Subset

_CODE_ROOT = Path(__file__).resolve().parents[1]


def _resolve_code_root() -> Path:
    here = Path(__file__).resolve()
    for base in (here.parents[1], here.parents[2]):
        if (base / "tri_cfm_net.py").is_file():
            return base
        if (base.parent / "tri_cfm_net.py").is_file():
            return base.parent
    return here.parents[1]


_CODE_ROOT = _resolve_code_root()
_REPO = _CODE_ROOT.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from model_architecture_cfm_landseg.data.datasets import BijieTripleStreamDataset, L4STripleStreamDataset
from model_architecture_cfm_landseg.data.splits import BijieRawDataset, build_bijie_split, build_l4s_split
from model_architecture_cfm_landseg.tri_cfm_net import TriEncoderCFMNet


def load_checkpoint(
    ckpt_path: Path,
    *,
    ctx_ch: int,
    pyramid_width: int,
    flow_combine_scale: float,
    flow_steps: int,
    device: torch.device,
) -> Tuple[TriEncoderCFMNet, float]:
    state = torch.load(ckpt_path, map_location=device)
    model = TriEncoderCFMNet(
        rgb_ch=3,
        dem_ch=1,
        ctx_ch=ctx_ch,
        pyramid_width=pyramid_width,
        flow_combine_scale=flow_combine_scale,
        inference_flow_steps=flow_steps,
    )
    model.load_state_dict(state["model"])
    model.to(device)
    model.eval()
    thr = float(state.get("metric_threshold", 0.6))
    return model, thr


def _minmax_rgb_uint8(rgb_chw: np.ndarray) -> np.ndarray:
    x = rgb_chw.transpose(1, 2, 0).astype(np.float32)
    for c in range(3):
        mn, mx = float(x[:, :, c].min()), float(x[:, :, c].max())
        if mx > mn:
            x[:, :, c] = (x[:, :, c] - mn) / (mx - mn)
        x[:, :, c] = np.clip(x[:, :, c], 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def _mask_uint8(mask_hw: np.ndarray) -> np.ndarray:
    return ((mask_hw > 0).astype(np.uint8) * 255)


def _prob_heatmap_uint8(rgb_uint8: np.ndarray, prob_hw: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend continuous sigmoid probability [0,1] from blue (0) to red (1) over RGB."""
    p = np.clip(prob_hw.astype(np.float32), 0.0, 1.0)[..., None]
    red = np.array([255.0, 0.0, 0.0], dtype=np.float32).reshape(1, 1, 3)
    blue = np.array([0.0, 0.0, 255.0], dtype=np.float32).reshape(1, 1, 3)
    overlay = p * red + (1.0 - p) * blue
    blended = (1.0 - alpha) * rgb_uint8.astype(np.float32) + alpha * overlay
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


@torch.no_grad()
def predict_mask_and_prob(
    model: TriEncoderCFMNet,
    batch: dict,
    device: torch.device,
    threshold: float,
    flow_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rg = batch["stream_rgb"].float().to(device)
    dem = batch["stream_dem"].float().to(device)
    ctx = batch["stream_ctx"].float().to(device)
    out = model(
        rg,
        dem,
        ctx,
        gt_mask=None,
        inference_flow_steps=int(flow_steps) if flow_steps > 0 else 0,
    )
    prob = torch.sigmoid(out["logits_aux"])[:, 0].cpu().numpy()
    return (prob >= threshold).astype(np.uint8), prob


def _pick_indices(n_total: int, n_pick: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    n_pick = min(n_pick, n_total)
    return sorted(rng.sample(range(n_total), n_pick))


def _bijie_stem(raw: BijieRawDataset, idx: int) -> str:
    return raw.files[idx].stem


def _export_bijie(
    *,
    out_dir: Path,
    val_subset,
    indices: List[int],
    model: TriEncoderCFMNet,
    device: torch.device,
    threshold: float,
    flow_steps: int,
    resize_to: int,
    split_name: str,
) -> List[str]:
    triple = BijieTripleStreamDataset(val_subset, resize_to=resize_to, transform=None)
    subset = Subset(triple, indices)
    out_dir.mkdir(parents=True, exist_ok=True)
    stems: List[str] = []
    for i in range(len(subset)):
        item = subset[i]
        stem = f"val_{indices[i]:04d}"
        batch = {
            "stream_rgb": item["stream_rgb"].unsqueeze(0),
            "stream_dem": item["stream_dem"].unsqueeze(0),
            "stream_ctx": item["stream_ctx"].unsqueeze(0),
        }
        pred, prob = predict_mask_and_prob(model, batch, device, threshold, flow_steps)
        rgb_u8 = _minmax_rgb_uint8(item["stream_rgb"].numpy())
        gt = item["mask"].numpy()
        if gt.ndim == 3:
            gt = gt[0]
        Image.fromarray(rgb_u8).save(out_dir / f"{stem}_image.png")
        Image.fromarray(_mask_uint8(gt)).save(out_dir / f"{stem}_mask_gt.png")
        Image.fromarray(_mask_uint8(pred[0])).save(out_dir / f"{stem}_mask_pred.png")
        Image.fromarray(_prob_heatmap_uint8(rgb_u8, prob[0])).save(out_dir / f"{stem}_heatmap.png")
        stems.append(stem)
    (out_dir / "samples_list.txt").write_text(
        f"# {split_name}\n# threshold={threshold}\n" + "\n".join(stems) + "\n",
        encoding="utf-8",
    )
    return stems


def _export_l4s(
    *,
    out_dir: Path,
    root: Path,
    indices: List[int],
    model: TriEncoderCFMNet,
    device: torch.device,
    threshold: float,
    flow_steps: int,
    resize_to: int,
) -> List[str]:
    ds = L4STripleStreamDataset(root, ids=indices, resize_to=resize_to, transform=None)
    out_dir.mkdir(parents=True, exist_ok=True)
    stems: List[str] = []
    for i in range(len(ds)):
        item = ds[i]
        stem = ds.img_paths[i].stem.replace("image_", "")
        batch = {
            "stream_rgb": item["stream_rgb"].unsqueeze(0),
            "stream_dem": item["stream_dem"].float().unsqueeze(0),
            "stream_ctx": item["stream_ctx"].unsqueeze(0),
        }
        pred, prob = predict_mask_and_prob(model, batch, device, threshold, flow_steps)
        rgb_u8 = _minmax_rgb_uint8(item["stream_rgb"].numpy())
        gt = item["mask"].numpy()
        if gt.ndim == 3:
            gt = gt[0]
        Image.fromarray(rgb_u8).save(out_dir / f"{stem}_image.png")
        Image.fromarray(_mask_uint8(gt)).save(out_dir / f"{stem}_mask_gt.png")
        Image.fromarray(_mask_uint8(pred[0])).save(out_dir / f"{stem}_mask_pred.png")
        Image.fromarray(_prob_heatmap_uint8(rgb_u8, prob[0])).save(out_dir / f"{stem}_heatmap.png")
        stems.append(stem)
    (out_dir / "samples_list.txt").write_text(
        f"# landslide4sense\n# threshold={threshold}\n" + "\n".join(stems) + "\n",
        encoding="utf-8",
    )
    return stems


def _bijie_dataset_root(path: Path) -> Path:
    path = path.expanduser().resolve()
    if (path / "landslide").is_dir():
        return path
    inner = path / "Bijie-landslide-dataset"
    if inner.is_dir():
        return inner
    raise FileNotFoundError(f"Bijie layout not found under {path}")


def parse_args():
    p = argparse.ArgumentParser(description="Export qualitative segmentation triplets.")
    p.add_argument("--bijie-root", type=str, required=True)
    p.add_argument("--l4s-root", type=str, required=True)
    p.add_argument("--bijie-checkpoint", type=Path, default=None)
    p.add_argument("--l4s-checkpoint", type=Path, default=None)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=_CODE_ROOT / "paper_submission_bundle/qualitative_segmentation_11",
    )
    p.add_argument("--num-samples", type=int, default=11)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resize-to", type=int, default=256)
    p.add_argument("--pyramid-width", type=int, default=48)
    p.add_argument("--flow-combine-scale", type=float, default=0.5)
    p.add_argument("--flow-steps", type=int, default=6)
    p.add_argument("--metric-threshold", type=float, default=-1.0)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    bijie_root = _bijie_dataset_root(Path(args.bijie_root))
    l4s_root = Path(args.l4s_root).expanduser().resolve()
    if not (l4s_root / "TrainData" / "img").is_dir():
        raise SystemExit(f"L4S TrainData/img not found under {l4s_root}")
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    bijie_ckpt = args.bijie_checkpoint or (_REPO / "runs/bijie/tri_encoder_cfm_v2/checkpoint/best.pt")
    l4s_ckpt = args.l4s_checkpoint or (
        _REPO / "runs/landslide4sense/tri_encoder_cfm_v2/checkpoint/best.pt"
    )
    if not bijie_ckpt.is_file():
        raise SystemExit(f"Bijie checkpoint not found: {bijie_ckpt}")
    if not l4s_ckpt.is_file():
        raise SystemExit(f"L4S checkpoint not found: {l4s_ckpt}")

    bijie_model, thr_b = load_checkpoint(
        bijie_ckpt,
        ctx_ch=4,
        pyramid_width=args.pyramid_width,
        flow_combine_scale=args.flow_combine_scale,
        flow_steps=args.flow_steps,
        device=device,
    )
    l4s_model, thr_l = load_checkpoint(
        l4s_ckpt,
        ctx_ch=6,
        pyramid_width=args.pyramid_width,
        flow_combine_scale=args.flow_combine_scale,
        flow_steps=args.flow_steps,
        device=device,
    )
    if args.metric_threshold >= 0:
        thr_b = thr_l = args.metric_threshold

    _, val_bijie_raw, _ = build_bijie_split(bijie_root, seed=args.seed)
    _, val_l4s_ids, _ = build_l4s_split(l4s_root, seed=args.seed)

    # Separate positive and non-landslide indices within Bijie val split
    pos_val_indices = [
        i for i in range(len(val_bijie_raw)) if (val_bijie_raw[i]["mask"] > 0).any()
    ]
    neg_val_indices = [
        i for i in range(len(val_bijie_raw)) if not (val_bijie_raw[i]["mask"] > 0).any()
    ]

    ls_pick = _pick_indices(len(pos_val_indices), args.num_samples, args.seed)
    nls_pick = _pick_indices(len(neg_val_indices), args.num_samples, args.seed + 1)
    ls_idx = [pos_val_indices[k] for k in ls_pick]
    nls_idx = [neg_val_indices[k] for k in nls_pick]

    l4s_pick = _pick_indices(len(val_l4s_ids), args.num_samples, args.seed + 2)
    l4s_idx = [val_l4s_ids[k] for k in l4s_pick]

    dir_ls = out / "bijie_landslide"
    dir_nls = out / "bijie_non_landslide"
    dir_l4s = out / "landslide4sense"

    print(f"Bijie checkpoint: {bijie_ckpt} (threshold={thr_b}, flow_steps={args.flow_steps})")
    print(f"L4S checkpoint: {l4s_ckpt} (threshold={thr_l}, flow_steps={args.flow_steps})")
    print(f"Output: {out}")

    s1 = _export_bijie(
        out_dir=dir_ls,
        val_subset=val_bijie_raw,
        indices=ls_idx,
        model=bijie_model,
        device=device,
        threshold=thr_b,
        flow_steps=args.flow_steps,
        resize_to=args.resize_to,
        split_name="bijie_landslide_val",
    )
    s2 = _export_bijie(
        out_dir=dir_nls,
        val_subset=val_bijie_raw,
        indices=nls_idx,
        model=bijie_model,
        device=device,
        threshold=thr_b,
        flow_steps=args.flow_steps,
        resize_to=args.resize_to,
        split_name="bijie_non_landslide_val",
    )
    s3 = _export_l4s(
        out_dir=dir_l4s,
        root=l4s_root,
        indices=l4s_idx,
        model=l4s_model,
        device=device,
        threshold=thr_l,
        flow_steps=args.flow_steps,
        resize_to=args.resize_to,
    )

    (out / "README.txt").write_text(
        f"""Qualitative segmentation export ({args.num_samples} per folder)
================================================================

  bijie_landslide/      — Bijie landslide/ (GT + pred)
  bijie_non_landslide/  — Bijie non-landslide/ (empty GT; pred should be empty)
  landslide4sense/      — L4S TrainData (GT + pred)

Files per stem: {{stem}}_image.png, {{stem}}_mask_gt.png, {{stem}}_mask_pred.png

Checkpoints:
  Bijie: {bijie_ckpt} (thr={thr_b})
  L4S:   {l4s_ckpt} (thr={thr_l})

Stems:
  bijie_landslide: {', '.join(s1)}
  bijie_non_landslide: {', '.join(s2)}
  landslide4sense: {', '.join(s3)}
""",
        encoding="utf-8",
    )
    print("Done.")
    print(f"  {dir_ls.name}: {len(s1)}")
    print(f"  {dir_nls.name}: {len(s2)}")
    print(f"  {dir_l4s.name}: {len(s3)}")


if __name__ == "__main__":
    main()
