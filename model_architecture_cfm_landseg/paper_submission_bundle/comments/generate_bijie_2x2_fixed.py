import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import matplotlib as mpl

# Set font size
mpl.rcParams.update({'font.size': 12})

csv_path = Path("/Users/samreedhbhuyan/Desktop/Win_C/CSIR_NEIST/SAM/runs/bijie/tri_encoder_cfm_v2/results/epoch_metrics.csv")
out_path = Path("/Users/samreedhbhuyan/Desktop/Win_C/CSIR_NEIST/SAM/model_architecture_cfm_landseg/paper_submission_bundle/comments/bijie_Fig03_train_val_2x2.png")

df = pd.read_csv(csv_path)

fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), sharex=True)
axes = axes.ravel()

metrics = [
    ("train_loss", "val_loss", "Loss"),
    ("train_acc", "val_acc", "Accuracy"),
    ("train_f1", "val_f1", "F1"),
    ("train_iou", "val_iou", "IoU"),
]

for i, (tk, vk, title) in enumerate(metrics):
    ax = axes[i]
    if tk in df.columns and df[tk].notna().any():
        ax.plot(df["epoch"], df[tk], label="Train", color="#009E73", linewidth=1.5)
    if vk in df.columns and df[vk].notna().any():
        ax.plot(df["epoch"], df[vk], label="Val", color="#D55E00", linewidth=1.5)
    
    ax.set_title(title, fontsize=12)
    # Match style exactly
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    # Bottom labels
    if i >= 2:
        ax.set_xlabel("Epoch", fontsize=12)
        
    # Set y limits based on the metric if possible
    if title == "Accuracy":
        ax.set_ylim(bottom=min(df["train_acc"].min(), df["val_acc"].min()) - 0.05, top=1.0)
    elif title in ["F1", "IoU"]:
        # no specific limits
        pass
        
    ax.legend(frameon=False, fontsize=12)

# If Loss is empty, add a small text so it's not confusing
if "train_loss" not in df.columns:
    axes[0].text(0.5, 0.5, "Loss data not logged\nfor Bijie dataset", ha='center', va='center', transform=axes[0].transAxes, fontsize=12, color='gray')

plt.tight_layout()
plt.savefig(out_path, dpi=600, bbox_inches="tight")
print(f"Saved {out_path}")
