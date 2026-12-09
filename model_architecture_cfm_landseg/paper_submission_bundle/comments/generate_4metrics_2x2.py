import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import matplotlib as mpl

# Set font size
mpl.rcParams.update({'font.size': 12})

def generate_2x2(csv_path, out_path):
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), sharex=True)
    axes = axes.ravel()

    metrics = [
        ("train_acc", "val_acc", "Accuracy"),
        ("train_f1", "val_f1", "F1"),
        ("train_iou", "val_iou", "IoU"),
        ("train_precision", "val_precision", "Precision"),
    ]

    for i, (tk, vk, title) in enumerate(metrics):
        ax = axes[i]
        if tk in df.columns and df[tk].notna().any():
            ax.plot(df["epoch"], df[tk], label="Train", color="#009E73", linewidth=1.5)
        if vk in df.columns and df[vk].notna().any():
            ax.plot(df["epoch"], df[vk], label="Val", color="#D55E00", linewidth=1.5)
        
        ax.set_title(title, fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        
        # Bottom labels
        if i >= 2:
            ax.set_xlabel("Epoch", fontsize=12)
            
        ax.legend(frameon=False, fontsize=12)

    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close(fig)

bijie_csv = Path("/Users/samreedhbhuyan/Desktop/Win_C/CSIR_NEIST/SAM/runs/bijie/tri_encoder_cfm_v2/results/epoch_metrics.csv")
l4s_csv = Path("/Users/samreedhbhuyan/Desktop/Win_C/CSIR_NEIST/SAM/runs/landslide4sense/tri_encoder_cfm_v2/results/epoch_metrics.csv")

bijie_out = Path("/Users/samreedhbhuyan/Desktop/Win_C/CSIR_NEIST/SAM/model_architecture_cfm_landseg/paper_submission_bundle/comments/bijie_Fig03_train_val_2x2_4metrics.png")
l4s_out = Path("/Users/samreedhbhuyan/Desktop/Win_C/CSIR_NEIST/SAM/model_architecture_cfm_landseg/paper_submission_bundle/comments/l4s_Fig03_train_val_2x2_4metrics.png")

generate_2x2(bijie_csv, bijie_out)
generate_2x2(l4s_csv, l4s_out)
