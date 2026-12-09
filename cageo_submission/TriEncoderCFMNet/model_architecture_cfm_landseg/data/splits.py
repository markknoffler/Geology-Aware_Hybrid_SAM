"""Dataset splitting helpers (70/20/10 train/val/test) for Landslide4Sense and Bijie."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset, random_split


class BijieRawDataset(Dataset):
    """Raw Bijie PNG loader returning RGB image, DEM tile, and binary mask."""

    def __init__(self, root_dir: str | Path, phase: str):
        self.root = Path(root_dir)
        self.phase = phase
        self.image_dir = self.root / "image"
        self.dem_dir = self.root / "dem"
        self.mask_dir = None if phase == "non-landslide" else (self.root / "mask")
        self.files = sorted(self.image_dir.glob("*.png"))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        img_fp = self.files[idx]
        name = img_fp.stem
        image = np.array(Image.open(img_fp))
        dem = np.array(Image.open(self.dem_dir / f"{name}.png"))
        if self.mask_dir is None:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        else:
            mask = np.array(Image.open(self.mask_dir / f"{name}.png"))
        return {"image": image, "dem": dem, "mask": mask}


def _has_foreground_h5(mask_path: Path) -> bool:
    import h5py

    with h5py.File(mask_path, "r") as handle:
        if "mask" in handle:
            arr = np.asarray(handle["mask"])
        else:
            arr = next(
                (np.asarray(handle[k]) for k in handle.keys() if np.asarray(handle[k]).ndim >= 2),
                np.zeros((1, 1)),
            )
    return bool((arr > 0).any())


def build_l4s_split(
    dataset_root: str | Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Stratified 70/20/10 split of positive and negative Landslide4Sense patches
    into (train_ids, val_ids, test_ids), matching the manuscript protocol.
    """
    root = Path(dataset_root)
    img_dir = root / "TrainData" / "img"
    mask_dir = root / "TrainData" / "mask"
    if not img_dir.is_dir():
        raise FileNotFoundError(
            f"Landslide4Sense TrainData/img not found under {root}."
        )
    files = sorted(img_dir.glob("*.h5"))
    n = len(files)
    if n == 0:
        raise ValueError(f"No .h5 images found under {img_dir}.")

    pos_ids: List[int] = []
    neg_ids: List[int] = []
    for idx, img_fp in enumerate(files):
        mask_fp = mask_dir / img_fp.name.replace("image_", "mask_")
        if mask_fp.is_file() and _has_foreground_h5(mask_fp):
            pos_ids.append(idx)
        else:
            neg_ids.append(idx)

    g = torch.Generator().manual_seed(seed)

    def _split_ids(id_list: List[int]):
        if not id_list:
            return [], [], []
        perm = torch.randperm(len(id_list), generator=g).tolist()
        shuffled = [id_list[i] for i in perm]
        n_tr = int(round(len(shuffled) * train_ratio))
        n_va = int(round(len(shuffled) * val_ratio))
        n_tr = min(n_tr, len(shuffled))
        n_va = min(n_va, len(shuffled) - n_tr)
        return shuffled[:n_tr], shuffled[n_tr : n_tr + n_va], shuffled[n_tr + n_va :]

    tr_p, va_p, te_p = _split_ids(pos_ids)
    tr_n, va_n, te_n = _split_ids(neg_ids)
    return sorted(tr_p + tr_n), sorted(va_p + va_n), sorted(te_p + te_n)


def build_bijie_split(
    dataset_root: str | Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    seed: int = 42,
):
    """
    Merge positive (landslide) and negative (non-landslide) Bijie samples and
    split 70/20/10 into (train_raw, val_raw, test_raw).
    """
    root = Path(dataset_root)
    if not (root / "landslide").exists() and (root / "Bijie-landslide-dataset").exists():
        root = root / "Bijie-landslide-dataset"

    landslide = BijieRawDataset(root / "landslide", phase="landslide")
    nonlandslide = BijieRawDataset(root / "non-landslide", phase="non-landslide")
    if len(landslide) == 0 or len(nonlandslide) == 0:
        raise ValueError(
            f"Bijie dataset appears empty at {root}. Expected 'landslide/image' and 'non-landslide/image'."
        )

    g = torch.Generator().manual_seed(seed)

    def _split(ds: Dataset):
        n = len(ds)
        n_tr = int(train_ratio * n)
        n_va = int(val_ratio * n)
        sizes = [n_tr, n_va, n - n_tr - n_va]
        return random_split(ds, sizes, generator=g)

    tl, vl, sl = _split(landslide)
    tn, vn, sn = _split(nonlandslide)
    return ConcatDataset([tl, tn]), ConcatDataset([vl, vn]), ConcatDataset([sl, sn])
