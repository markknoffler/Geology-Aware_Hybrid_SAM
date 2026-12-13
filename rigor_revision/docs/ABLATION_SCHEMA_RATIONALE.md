# The ablation schema: what each split is for and what a convincing paper needs it to show

> **How to cite this document:** `rigor_revision/docs/ABLATION_SCHEMA_RATIONALE.md`.
> Part I (sections 0-7) explains *what* each ablation is, *why* it is in the schema, and *what result a convincing paper needs* (design intent).
> Part II (sections M, 8-14) explains *what was run*, with which settings and seeds, *what was expected versus what was observed*, the full result tables, the Sikkim test set, and the retrained baselines.
> The dated decisions are in `research_logs.md` (entries P3-ablation/*, P4-crossregion/*); tables are regenerated from the result files by the scripts named in each section.
>
> Contents: 0 Principles · 1 Stream ablations · 2 Fusion ablations · 3 Flow-matching ablations · 4 Loss ablations · 5 Capacity · 6 Non-training experiments · 7 What the schema must say ·
> 8 Run status · 9 Configurations, seeds, hyperparameters (9.5: is the paper regime exactly the manuscript?) · 10 Expected vs observed · 11 Full ablation tables · 12 Sikkim in depth · 13 Retrained baselines: verification, in-domain and Sikkim tables · **M Metrics (definitions; read first)** · **14 Every run, every metric (all tables, with the values a good paper needs)**

**Status of this document.** It states the *purpose* of every run and the outcome a reviewer-proof paper would need, written as design intent. It contains no results.
It was written after the first runs existed, so it is not a pre-registration; the dated record of what was actually decided and when is `research_logs.md`.
"If the opposite happens" tells you how the paper must change its claim, not that the run failed.

## 0. Principles that apply to every split

* **One change per run.** Each variant removes or replaces exactly one component so a difference can be attributed.
* **Same regime as the reference.** Ablations are trained with the manuscript's settings (200 epochs Landslide4Sense / 150 Bijie, batch 8, AdamW 3e-4, weight decay 1e-4, plateau scheduler patience 15, FP32, same 70/20/10 split with seed 42) so that any gap is the component and not the training budget. The full model is *not* retrained; its published numbers are the reference.
* **Seeds.** A single seed cannot separate a component effect from initialisation noise; the schema asks for several training seeds per variant wherever compute allows, and statistics (mean ± std, Welch test, bootstrap CI over images).
* **Selection without test leakage.** Checkpoint and threshold are chosen on validation only; the test split is touched once.
* **One aggregation rule.** Pooled (micro) counts everywhere, so Table 2/3-type inconsistencies cannot arise from mixing aggregation procedures.

## 1. Stream ablations (does each encoder earn its place?)

| Variant | What is removed | Question | What a good paper needs | If the opposite happens |
|:--|:--|:--|:--|:--|
| `no_rgb` | optical encoder | Is the optical stream necessary when DEM + context are present? | A clear drop: optical texture/colour carries the dominant signal and the other streams cannot replace it. | If nothing drops, the "tri-modal" claim reduces to "the context stack is enough"; the paper must say the RGB stream is redundant with the context stack (which contains RGB for L4S). |
| `no_dem` | DEM + Sobel-slope encoder | Is a dedicated terrain stream needed, or does the context stack already carry the terrain? | A drop that is larger on the dataset where terrain matters more (Landslide4Sense, mountainous multi-region) than where the DEM is a rendered tile (Bijie). | No drop = the dedicated terrain encoder is not justified; the geomorph prior then loses its motivation. |
| `no_ctx` | context-stack encoder | Is the third stream needed? | A drop; this is the direct test of "tri" in TriEncoderCFMNet versus the dual-stream baseline. | No drop = the model is effectively dual-stream and the novelty over `dual_stream_gated` must come from elsewhere. |
| `rgb_only` | DEM and context streams | Lower bound for multimodality. | The weakest multi-run result of the schema: all multimodal variants should sit above it. | If it is competitive, multimodal input is not what drives performance. |
| `ctx_only` | RGB and DEM streams | Is the context stack alone a sufficient input? | Below the full tri-modal set; also a consistency check against `rgb_only`. | If it matches the full model, the architecture is over-engineered for the data. |
| `info_no_topo` | topography *information* zeroed in every stream (DEM, slope; the encoders stay) | Is topography informative at all, as opposed to the extra encoder merely adding parameters? | A drop, and a drop that is *not* explained by parameter count (the architecture is identical to full). | No drop = topography does not help in this data; the "geology-aware" framing would not be supported. |

## 2. Fusion ablations (is the trimodal gated fusion better than simple alternatives?)

| Variant | Change | Question | What a good paper needs | If the opposite happens |
|:--|:--|:--|:--|:--|
| `fusion_mean` | gated fusion -> plain average | Does learned weighting beat the trivial baseline? | Clearly lower than gated fusion, beyond seed noise. | If equal, gating is decoration. |
| `fusion_concat` | gated fusion -> concat + 1x1 conv | Does gating beat the standard fusion used by most multimodal networks? | Lower than gated; this is the comparison reviewers care about most. | If equal, the paper cannot claim a fusion contribution. |
| `fusion_channelgate` | keep softmax stream gate, drop spatial gamma | Which half of the fusion (per-stream weights vs per-pixel modulation) carries the effect? | Full gated fusion >= channel-only; the spatial term should add something, otherwise it should be removed from the method. | If the spatial gate adds nothing, simplify the method. |

## 3. Conditional-flow-matching ablations (is the generative branch useful?)

| Variant | Change | Question | What a good paper needs | If the opposite happens |
|:--|:--|:--|:--|:--|
| `aux_only` | remove the whole flow branch and its losses | Does the CFM branch improve segmentation over the plain auxiliary head? | Full > `aux_only` beyond seed noise, on both datasets, and the improvement present with the *same* inference rule used for both models. | If `aux_only` is as good, the CFM branch is not shown to help; the method section must be reframed (e.g. flow matching as a regulariser) or the claim dropped. |
| `fm_loss_off` | keep the velocity network, train without FM/smoothness loss | Is it the flow *supervision* that helps, or just extra capacity? | Full > `fm_loss_off`; if so the benefit is attributable to the flow objective. | Equal to full = capacity, not flow matching, explains any effect. |

Companion **test-time** experiments for this branch (run on trained checkpoints, no retraining): sweep of the number of flow steps K, sweep of the flow-contribution scale, and replacing the untrained 1x1 read-out by a principled one.
Purpose: show whether the flow output adds information at inference, and whether the result depends on the random read-out initialisation. A paper that claims a flow contribution needs the K-sweep to rise (or at least stay flat) with K and the scale sweep to peak above zero.

## 4. Loss ablations (which terms matter?)

| Variant | Change | Question | What a good paper needs | If the opposite happens |
|:--|:--|:--|:--|:--|
| `no_geo` | drop geomorphological DEM-alignment term | Does the geology prior improve segmentation or boundary quality? | Full > `no_geo`; ideally also visible in boundary-sensitive metrics or in cross-region transfer, where a prior should help most. | No difference in-domain but a benefit cross-region would still support the prior; no difference anywhere means it should be presented as optional. |
| `no_vsmooth` | drop velocity-smoothness term | Is the smoothness regulariser needed for stable flow training? | Small or no effect on accuracy but visibly smoother/stabler training. | If removing it helps, drop it from the objective. |
| `bce_dice` | Tversky -> BCE + Dice | Is the asymmetric Tversky choice justified? | Tversky(0.6/0.4) >= BCE+Dice on precision-sensitive metrics. | If BCE+Dice is equal or better, the loss choice should be presented as a design preference, not a contribution. |
| `tversky_sym` | alpha = beta = 0.5 | Does the false-positive weighting matter, separately from Tversky vs BCE? | Different precision/recall balance, same or lower F1 than 0.6/0.4. | Equal = the asymmetric weights are not a contribution. |

## 5. Capacity and design details

| Variant | Change | Question | What a good paper needs |
|:--|:--|:--|:--|
| `width24` / `width64` | half / larger pyramid width | Is the result capacity-limited, and is the method's size reasonable? | Performance should rise monotonically but saturate; the default width should sit near the knee. Strong gains at 64 would mean the ablation conclusions might be capacity-confounded. |
| `no_dem_slope` | DEM encoder without the internal Sobel slope channel | Does explicit slope add anything beyond what a CNN can learn from elevation? | A small positive effect from explicit slope (the physical-prior argument). No effect means the hand-crafted slope is redundant. |

## 6. Non-training experiments and why each is in the schema

* **Aggregation audit.** Re-computes the same predictions with the repository's batch-mean aggregation and with pooled counts. Purpose: show whether the discrepancy the reviewer saw between two tables can be produced by aggregation alone. A good paper reports one pooled definition and states the other as a sensitivity analysis.
* **Test-time modality knock-outs (zero / shuffle a stream or the topography information).** Purpose: separate *what a trained model relies on* from *what is necessary to train it*. For a "multimodal" claim, a trained model should degrade when a modality is removed and degrade *more* when it is replaced by a wrong-location modality (shuffle), showing that the information is used and is spatially specific.
* **Zero-shot cross-region evaluation (Bijie -> Sikkim, NE India), thresholds frozen from source validation.** Purpose: the only direct evidence for a "cross-regional" title. A good paper needs the model to retain a clearly useful fraction of in-domain performance on a region it has never seen, and the stream/fusion ablations to rank the same way there as in-domain (consistency of conclusions). A large unexplained collapse means the title must be changed to a zero-shot-transfer claim with the degradation reported.
* **DEM removed at test time on the cross-region set.** Purpose: whether transfer depends on a DEM source that differs between regions.
* **Oracle-threshold and visibility-QC subsets.** Purpose: separate "the model is miscalibrated across regions" (threshold problem) from "the labels or imagery are poor" (data problem), so the reported drop is not blamed on the wrong cause.
* **Per-seed read-out inspection.** Purpose: expose whether any reported flow-branch effect is a property of the method or of a random initialisation.

## 7. What the finished schema must be able to say

1. Which components are *necessary* (removing them hurts, beyond seed noise, in-domain and cross-region).
2. Which are *neutral* (should be demoted from "contribution" to "design choice").
3. Which are *harmful* under the paper's regime (should be changed).
Every one of these three answers is publishable; an ablation table that cannot reach any of them (single seed, mismatched regime, mixed aggregation) is what the review rejected.

---

# Part II: configurations, expectations, results and the Sikkim test (added 2026-12-13)

Part I above is the design intent. Part II records what was actually run, with what settings and seeds, what I expected, and what came out.
All numbers are pooled (micro) pixel metrics on held-out test images, with the checkpoint and threshold chosen on validation only.
They are **not** comparable to the manuscript's tables, which report best-epoch *validation* scores averaged per image (research log P2-audit/02 shows that this averaging inflates Bijie F1 from 0.50 to 0.67 for identical predictions).

## M. Metrics: what every number in Part II is, and how it is calculated

**Every result table in this document (sections 11-14) uses the metrics below.** Section 14 lists every run with all of them.
The code is `metrics_rigor.py` (our model and baselines use the same functions). The manuscript's own metric is reproduced in `run_variant.py::repo_metric`.

### M.1 Pixel metrics (the five columns of the manuscript's Bijie and Landslide4Sense tables)

Every pixel of every image in a split is one of four kinds. "Landslide" means the predicted probability is at or above the threshold *t*.

| Count | Meaning |
|:--|:--|
| TP (true positive) | predicted landslide, really landslide |
| FP (false positive) | predicted landslide, really background (a false alarm) |
| FN (false negative) | predicted background, really landslide (a missed landslide) |
| TN (true negative) | predicted background, really background |

**Pooled (micro):** TP, FP, FN and TN are summed over *all* pixels of *all* images in the split first, and each metric is then computed once from those four totals. So the five numbers describe one confusion matrix and agree with each other (F1 = 2PR/(P+R) exactly).

| Metric | Formula | What it answers | Range | Watch out for |
|:--|:--|:--|:--|:--|
| **Accuracy** | (TP+TN) / all pixels | share of all pixels labelled correctly | 0-1 | 97 % of Bijie test pixels and 94 % of Sikkim pixels are background. A model that predicts *nothing* already scores 0.972 / 0.944 ("predict-nothing floor" in section 14). Accuracy alone says almost nothing here. |
| **Precision (P)** | TP / (TP+FP) | of the pixels called landslide, what share really is | 0-1 | high P with low R = a cautious model that misses landslides |
| **Recall (R)** | TP / (TP+FN) | of the real landslide pixels, what share was found | 0-1 | high R with low P = many false alarms |
| **F1** | 2TP / (2TP+FP+FN) = 2PR/(P+R) | balance of P and R; the **headline metric** | 0-1 | ignores TN, so the background majority cannot inflate it |
| **IoU** (Jaccard) | TP / (TP+FP+FN) | overlap of predicted and true landslide area | 0-1 | always equals F1/(2-F1), so it ranks models the same way as F1 |

### M.2 Columns this revision adds

| Column | How it is calculated | Why it is there |
|:--|:--|:--|
| **F1 95% CI** | resample the test *images* with replacement 1000 times, recompute pooled F1 each time, take the 2.5th and 97.5th percentiles | tells you whether two F1 values are really different; overlapping intervals = "better" cannot be claimed |
| **± (mean±sd)** | sample standard deviation of the metric across training seeds (0, 1, 2) | seed-to-seed noise. A difference smaller than about 2 sd is not a finding. |
| **F1 per landslide image** | F1 of each image that contains a landslide, then averaged over those images | shows whether small landslides are found, not just the big ones that dominate pooled F1 |
| **Image sensitivity** | share of landslide images flagged (an image is flagged if >= 20 pixels are predicted as landslide, the manuscript's rule) | "does it raise the alarm when there is a landslide?" |
| **Image specificity** | share of landslide-free images *not* flagged (1 - false-alarm rate) | "does it stay quiet on clean terrain?" |
| **Image AUROC** | area under the ROC curve, scoring each image by its highest pixel probability | threshold-free detection quality. 0.5 = chance, 1.0 = perfect. |
| **Threshold** | the probability cut-off *t* that gives the best pooled F1 on **validation**, searched over {0.01, 0.02, 0.03, 0.05, 0.075, ..., 0.95}; then frozen and applied once to test and to Sikkim | the test set never chooses anything. A chosen value of 0.01 or 0.95 is a warning sign: the model collapsed or is badly calibrated. |
| **Best epoch / epochs** | epoch of the checkpoint with the best validation pooled F1 / epochs actually trained | best epoch 1 of 150 means training never improved (LinkNet on Bijie) |
| **Oracle F1** (Sikkim only) | best F1 if the threshold were tuned on Sikkim itself | upper bound. A big gap to the frozen-threshold F1 means a calibration problem, not a recognition problem. |
| **Transfer** (Sikkim only) | Sikkim F1 / Bijie test F1 | share of in-domain skill that survives in a new region |

### M.3 The manuscript's metric, and why the two kinds of numbers differ

The manuscript tables (Tables 2-3 and the `*_best_validation_summary.csv` files) use the repository's `pixel_metrics_from_logits`. It works differently from M.1:
* P, R, F1, IoU and accuracy are computed **separately for each image**, with a small constant (1e-6) added to the top and bottom of every fraction.
* These per-image values are averaged within each batch (8 images in `train.py`, 32 in the baseline scripts), and the batch values are averaged over the validation set.
* Threshold 0.6 is used for TriEncoderCFMNet and 0.5 for the baselines. The epoch is the best validation epoch, and no test set is used.

**Why this inflates the numbers.** For an image with no landslide, where the model also predicts none, TP = FP = FN = 0. The added constant then makes P = R = F1 = IoU = 1e-6/1e-6 = **1.0**. Every empty image therefore scores a perfect 1.0, and 400 of the 554 Bijie validation images (72 %) are empty.

* **Measured proof:** the retrained LinkNet on Bijie never predicts a single landslide pixel. Its pooled F1 is **0.000**. The manuscript metric gives it **F1 0.733, precision 1.000, IoU 0.733** (section 14.2 a).
* **Second symptom:** averaging per image lets P and R *both* exceed F1, which is impossible for one confusion matrix. Example: manuscript UNet on Bijie has P 0.891, R 0.933, F1 0.873.

**Rule for reading Part II.** Only section 14.2 uses the manuscript metric, and only to check that a retrained model matches the manuscript. Every other table uses the pooled test metrics of M.1-M.2. The two kinds of numbers must never be compared with each other.

### M.4 Evaluation sets

| Set | Images | With / without landslide | Used for |
|:--|--:|:--|:--|
| Bijie validation | 554 | 154 / 400 | checkpoint and threshold choice; manuscript-metric verification |
| Bijie test | 278 | 77 / 201 | in-domain result (used once) |
| L4S validation | 760 | 446 / 314 | checkpoint and threshold choice |
| L4S split test | 379 | 223 / 156 | in-domain result |
| L4S official test | 800 | 536 / 264 | in-domain result on the competition test set, never seen in any choice |
| Sikkim all | 714 | 238 / 476 | zero-shot cross-region result (models trained on Bijie only) |
| Sikkim QC subset | 532 | 56 / 476 | same, keeping only the positives whose scar is visible |
| Sikkim QC positives | 56 | 56 / 0 | outline quality when the landslide is visible |


## 8. Status of the runs (2026-12-13, 12:00 IST)

| Campaign | What | Planned | Finished | Status |
|:--|:--|--:|--:|:--|
| Pilot regime (results/main) | 19 variants incl. `full`, Bijie 3 seeds for the 9 core variants, L4S 1-2 seeds | 74 (37 per dataset) | Bijie 36/37, L4S 23/37 | closed (stopped by PID when the user required the paper regime; L4S core variants have 1-2 seeds) |
| **Paper regime (results/paper)** | 18 ablations x 2 datasets at seed 0, then the 8 core ablations at seeds 1, 2 (68 jobs, 2 in parallel). `full` deliberately not included | 68 | 24 (+2 running) | **running, about 35 % done; at ~2.2 h per pair of jobs the remainder needs roughly 40 more hours** |
| Sikkim zero-shot, pilot checkpoints | 9 core variants x 3 seeds, 3 inference modes, DEM on/off | 27 | 27 | done (`tables/CROSSREGION_SIKKIM_3seed.md`) |
| Sikkim zero-shot, paper checkpoints | 12 finished paper-regime Bijie ablations, seed 0 | 12 | running | `crossregion/crossregion_sikkim_paper_seed0.json` |
| **Full TriEncoderCFMNet, paper regime** (added 2026-12-13 on the user's instruction) | `full` with the verified manuscript settings: Bijie seeds 0, 1, 2 (then Sikkim zero-shot), Landslide4Sense seed 0 (verification only); the manuscript metric (thr 0.6, as `train.py`) is logged each epoch and compared with Tables 2/3 in section 13.1 before Sikkim is interpreted | 4 | started (`queue_full_paper.sh`) | `results/paper/*/full/`, `crossregion/crossregion_sikkim_paper_full.json` |
| Retrained manuscript baselines (section 13) | 6 distinct baseline architectures under the manuscript-stated protocol: Bijie 3 seeds (+ Bijie test + Sikkim zero-shot) and Landslide4Sense seed 0 (+ split test + official test), with the manuscript's own metric tracked for verification | 24 | started 2026-12-13 (smoke tests first, then 2 lanes) | `results/baselines_paper/`, `tables/BASELINES_VERIFICATION_AND_SIKKIM_baselines_paper.md` |
| Test-time flow experiments | K sweep, scale sweep, read-out, modality knock-outs on pilot checkpoints | - | done | `testtime_bijie.json` |

So: **the full ablation study is not finished**, and the Sikkim evaluation is finished for the pilot checkpoints only.

## 9. Configurations, seeds and hyperparameters

### 9.1 TriEncoderCFMNet (ours), as re-implemented in `ablation_net.py` from the released modules

| Item | Value |
|:--|:--|
| Streams | RGB encoder (3 ch); DEM encoder (1 ch DEM + internal Sobel slope channel); context encoder (Bijie: RGB‖DEM = 4 ch; Landslide4Sense: R,G,B,NDVI,slope(B13),DEM(B14) = 6 ch) |
| Encoders | `PyramidEncoder`, pyramid width 48 |
| Fusion | tri-modal gated fusion: softmax weight per stream plus a per-pixel spatial gamma modulation |
| Heads | auxiliary segmentation head; conditional-flow-matching branch (`VelocityConditionalUNet`) on a mask latent with sigma 4.0 |
| Flow inference | K = 6 Euler steps, flow scale 0.5, 1x1 read-out: `random` (untrained, as released) or `inverse` (x / sigma) |
| Loss | 2.0 x Tversky(alpha 0.6, beta 0.4) + 1.0 x FM residual + 0.05 x velocity smoothness (both divided by max(1,(6 sigma)^2) = 576) + 0.15 x geomorphological DEM-alignment term |
| Parameters | 5.94 M (`aux_only` 4.16 M; single-stream variants 3.14 M; width 24/64: 2.76/9.20 M) |
| Inference modes reported | `aux` = auxiliary head, deterministic (used for checkpoint selection); `inverse` = flow with principled read-out (5 noise draws, mean reported); `released` = flow with the random read-out exactly as released (5 draws) |

### 9.2 Training regimes

| Setting | Paper regime (manuscript, verified in `train.py` and Algorithm 1) | Pilot regime (first campaign) |
|:--|:--|:--|
| Epochs | 200 Landslide4Sense / 150 Bijie, no early stopping, best validation checkpoint kept | at most 40, early stop after 10 epochs without improvement |
| Batch size | 8 | 32 |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-4, gradient clipping 1.0 | same |
| LR schedule | ReduceLROnPlateau on validation F1, factor 0.5, patience 15, cooldown 3, min lr 1e-7 | same with patience 3, cooldown 2 |
| Precision | FP32 | FP16 autocast |
| Augmentation | repository `AugmentTripleStream(p=0.5)` | same |
| Wall time per run | Bijie 0.7-1.5 h, L4S 1.3-2.7 h (2 jobs sharing one Quadro RTX 5000) | Bijie ~0.25 h, L4S ~0.35 h |

**Discrepancy to report:** the stored run log of the released full model (`runs/*/tri_encoder_cfm_v2/results/final_metrics.csv`) says 200 epochs and batch 32 *for Bijie too*, while `train.py` and Algorithm 1 say 150 epochs and batch 8 for Bijie. The paper regime follows the manuscript text. The manuscript should state which settings produced its numbers.

### 9.3 Data splits and seeds

| Dataset | Train | Val | Test | Extra test | Positive images (train / val / test) |
|:--|--:|--:|--:|:--|:--|
| Bijie (770 landslide + 2003 non-landslide tiles) | 1,941 | 554 | 278 | - | 539 / 154 / 77 |
| Landslide4Sense (3,799 labelled train patches) | 2,660 | 760 | 379 | official labelled test set, 800 patches (never used for any choice) | - |
| Sikkim, NE India (section 12) | **0** | **0** | 714 | - | - / - / 238 |

* Split seed 42 (stratified 70/20/10, the manuscript's split) for every run of every model.
* Training seeds 0, 1, 2 (torch and numpy) for the replicated variants. Flow-noise seeds 1000+i, i = 0..4.
* Bootstrap: 1,000 image resamples (500 on Sikkim), seed 0, for 95 % CIs.
* Threshold grid {0.01, 0.02, 0.03} ∪ {0.05, 0.075, ..., 0.95}; the threshold is chosen once on validation and frozen.

### 9.4 Manuscript baselines (`ablation_study/baseline_models`) and what they really are

| Name in manuscript | What the repository actually builds | Input on Bijie | Notes |
|:--|:--|:--|:--|
| UNet | 4-level UNet, base 32 ch | RGB | - |
| LinkNet | light LinkNet-style encoder-decoder, base 32 | RGB | not in the Bijie table of the manuscript |
| DeepLabV3+ | **torchvision `deeplabv3_resnet50`, no pretrained weights** | RGB | this is DeepLabV3 without the V3+ decoder, so the label is inaccurate |
| TransUNet, ShapeFormer, RMAU-Net, DEP-UNet, EMR-HRNet, GMNet | **one shared stand-in for all six**: the UNet above with a single transformer-attention bottleneck (`architectures.py`: "Approximate transformer/attention baselines with a shared transformer-UNet core") | RGB | their different numbers in the manuscript are seed noise of one architecture, not six methods. **This must be fixed or disclosed before resubmission.** |
| Dual-Stream UNet | two UNets (base 16), outputs concatenated | RGB + DEM x3 | - |
| Dual-Stream Gated (DiGATe-UNet) | Siamese EfficientNet-B4 (ImageNet-pretrained, frozen) with TransUp/UpFlex/GateFuse and deep supervision | RGB + DEM x3 | closest to its original paper |

**Which settings are "the paper's settings" for the baselines?** The manuscript (main_document.tex, line 325) says: *"All baselines in the ablation table are trained under the same protocol with the same split functions."* That protocol is the one stated for TriEncoderCFMNet:
* AdamW, lr 3e-4, weight decay 1e-4;
* ReduceLROnPlateau with patience 15;
* gradient clipping 1.0, batch 8;
* 200 epochs on Landslide4Sense and 150 on Bijie;
* best checkpoint by pooled validation F1 after a threshold sweep;
* 70/20/10 split.

The baseline scripts that actually produced the manuscript's baseline numbers did something else:
* 100 epochs, batch 32, Adam, no scheduler, no clipping;
* best epoch by per-image-mean validation F1 at a fixed threshold of 0.5;
* on Landslide4Sense, a 90/10 train/validation split.

The manuscript text and the code therefore disagree, and the reported baseline numbers are validation numbers.
The revision retrains every baseline under the **manuscript-stated protocol** (`baselines/run_baseline.py --regime paper`, results in `results/baselines_paper/`), keeping each model's own loss, inputs and augmentation:
* Tversky(alpha 0.3, beta 0.7);
* DiGATe additionally uses 0.6/0.4 deep supervision and a 1e-3 gate regulariser;
* FP32; flips, Gaussian noise and CLAHE.

Every epoch, the script also records the manuscript's own metric (per-image mean F1/IoU inside validation batches of 32, threshold 0.5), so each retrained baseline can be checked against its manuscript row (section 13.1).
`--regime repo` reproduces the original scripts exactly. It is used only if a baseline fails verification, to tell a training problem from a protocol effect.

### 9.5 Is the paper regime exactly the manuscript's model and settings?
Checked on 2026-12-13, not assumed:
* **Architecture: identical.**
  * Parameter counts: `AblNet(full)` 5,936,829 (Bijie) / 5,941,533 (L4S), exactly the same as the released `TriEncoderCFMNet` for both datasets.
  * Loading the released model's weights into `AblNet` (layer names remapped only) gives **bit-identical outputs** (max difference 0.0) for: the auxiliary logits (K = 0), the K = 6 flow logits with the as-released read-out, and the training-mode FM residual and velocity-smoothness terms. Both datasets were tested.
* **Hyperparameters: identical** to the manuscript text and the released `train.py`:
  * loss weights lambda_seg 2, lambda_fm 1, lambda_v 0.05, lambda_geo 0.15;
  * Tversky 0.6/0.4; latent sigma 4; alpha_cfm 0.5; K = 6 at evaluation and K = 0 for the auxiliary-head mode;
  * FM/smoothness normalisation 576;
  * AdamW 3e-4 / 1e-4; plateau (factor 0.5, patience 15, cooldown 3, min lr 1e-7); clip 1.0; batch 8; FP32; no early stopping;
  * **200 epochs Landslide4Sense, 150 epochs Bijie** (not 100: 100 epochs is the baseline scripts' setting);
  * best checkpoint by pooled validation F1 over a threshold sweep;
  * same augmentation class (`AugmentTripleStream`), same 70/20/10 split, split seed 42.
* **Remaining differences:**
  1. Threshold sweep grid: {0.01, 0.02, 0.03, 0.05 ... 0.95} instead of `train.py`'s 0.35 ... 0.85. Widened because selected thresholds hit the lower edge of the old grid (log P3-ablation/03).
  2. Training seeds 0, 1, 2 instead of 42.
  3. The full model was first excluded from the paper-regime queue on instruction. On 2026-12-13 the user asked for it so the model can be verified against the manuscript and then tested on Sikkim; it is now training (Bijie seeds 0-2, Landslide4Sense seed 0). The remaining ablation jobs are paused until the full model and baselines are done, then resumed (finished runs are skipped).
* **Manuscript inconsistencies found while checking:**
  * Bijie is said to be trained for 150 epochs (line 325), but the Bijie curve caption says "over 200 epochs", and the stored run log says 200 epochs at batch 32.
  * Table 2 lists TriEncoderCFMNet at F1 0.739 / P 0.859 / IoU 0.642, while `landslide4sense_best_validation_summary.csv` has 0.705 / 0.810 / 0.632 for the same model and epoch (111).

## 10. Expected versus observed, variant by variant

"Expected" is the design intent from Part I (what each run should show if the claimed contribution is real).
It was written after the first pilot runs existed, so it is **not** a pre-registered prediction.
"Observed" uses the pilot regime (3 seeds on Bijie) and the paper regime (seed 0 so far).
On Bijie, a single-seed difference below about 0.03-0.05 F1 is inside the bootstrap CI (278 test images, 77 positive).

| Variant | Expected if the contribution is real | Observed, Bijie | Observed, Landslide4Sense | Observed, Sikkim (pilot, 3 seeds) | Verdict so far |
|:--|:--|:--|:--|:--|:--|
| `no_rgb` | clear drop | pilot no change (0.518 vs 0.516); paper 0.593 | no change (0.700 paper, 0.697 pilot vs full 0.703) | no change (0.205 vs 0.206) | optical encoder **not necessary** when the context stack (which contains RGB) is present |
| `no_dem` | drop, larger on L4S | pilot no change; paper 0.612 | no change | small drop, 0.192 (p = 0.36); QC subset 0.198 vs 0.240 | dedicated DEM stream not necessary in-domain; weak hint of a cross-region benefit |
| `no_ctx` | drop | pilot no change; paper 0.629 (best of the batch) | **drop** on the official test set: 0.546 paper / 0.539 pilot vs 0.604 | no change (0.198) | context stream is what matters on L4S (it carries NDVI, slope, DEM) |
| `rgb_only` | weakest | **lowest group**: 0.464 paper, 0.422 pilot | 0.609 split test, 0.476 official (lowest) | (seed 0) 0.140 | as expected: **multimodal input matters** |
| `ctx_only` | below full | 0.477 paper, 0.391 pilot | 0.700 split / 0.575 official (close to full) | - | on L4S the context stack alone is almost enough |
| `info_no_topo` | drop not explained by parameters | pilot -0.022 (p = 0.22); paper 0.580 | **drop**: official 0.521 vs 0.604 | **drop**: 0.155 vs 0.206 (p = 0.008) | **topography is informative**, especially on L4S and cross-region |
| `fusion_mean` | clearly below gated | **drop**: pilot 0.421 vs 0.516 (p = 0.003); paper 0.485 | no change (0.703) | **drop**: 0.157 (p = 0.007) | **gated fusion helps on Bijie and cross-region**, not on L4S |
| `fusion_concat` | below gated | **drop**: pilot 0.440 (p < 0.001); paper 0.503 | no change | **drop**: 0.169 (p = 0.03) | same as `fusion_mean` |
| `fusion_channelgate` | full >= channel-only | pilot 0.510; paper 0.593 | no change | - | spatial gamma term not shown to add anything |
| `aux_only` | full > aux_only | aux_only nominally **better** (pilot 0.534 vs 0.516, p = 0.22); paper 0.585 | no change (0.707 vs 0.703); official 0.631 | no change (0.195) | **no evidence that the CFM branch helps** |
| `fm_loss_off` | full > fm_loss_off | pilot 0.538; paper **0.636 (highest)** | no change | - | flow supervision not shown to help |
| `no_geo` | full > no_geo, or a cross-region benefit | pilot 0.534 (nominally better); paper 0.598 | no change | no change (0.197) | geomorphological loss **neutral** |
| `no_vsmooth` | small or no effect | running | pilot no change | - | pending |
| `bce_dice`, `tversky_sym` | Tversky 0.6/0.4 >= alternatives | pilot 0.551 / 0.529 (both nominally better) | no change | - | loss choice is a design preference |
| `width24`, `width64` | rise and saturate near 48 | pilot 0.506 / 0.526 | 0.697 / 0.702 | - | flat; not capacity-limited |
| `no_dem_slope` | small benefit of explicit slope | pilot 0.540 (nominally better) | no change | - | hand-crafted slope channel redundant |

**Main problem found in the paper-regime batch.**
Every paper-regime Bijie ablation (0.46-0.64) scores well above the pilot-regime full model (0.516), because the longer FP32, batch-8 training helps every network.
A paper-regime variant can therefore only be compared with a **paper-regime full model**. That model was excluded from the queue at first; it is now training (section 8).
Until it finishes, the "dF1 vs full" column for the paper regime measures the training budget, not the component.
What *is* valid now is comparing paper-regime variants with each other.
That ranking agrees with the pilot regime:
* single streams (0.46-0.48) and mean/concat fusion (0.49-0.50) sit below every gated multi-stream variant (0.58-0.64);
* removing RGB, DEM, context, flow or the geomorph loss leaves a gated multi-stream model in the 0.58-0.64 band.

## 11. Full ablation tables

> This section shows F1 only. **Every metric for every run (accuracy, precision, recall, F1, IoU, confidence interval, image-level detection, threshold, epoch) is in section 14**; definitions are in section M.

Complete tables (both inference modes, all splits, precision/recall/IoU/validation F1/parameters/hours) are in `tables/ABLATION_PAPER_VS_PILOT.md` (regenerate with `python tools/compare_regimes.py`).
Pilot-only tables with Welch tests are in `tables/ABLATION_TABLES.md`.
The F1 summary in `aux` mode:

| Variant | Bijie test, paper (s0) | Bijie test, pilot (mean±sd, n) | L4S split test, paper (s0) | L4S split test, pilot | L4S official test, paper (s0) | L4S official test, pilot |
|:--|:--|:--|:--|:--|:--|:--|
| full | not trained | 0.516±0.008 (3) | not trained | 0.703±0.002 (2) | not trained | 0.604±0.007 (2) |
| no_rgb | 0.593 | 0.518±0.033 (3) | 0.700 | 0.697±0.004 (2) | 0.593 | 0.598±0.004 (2) |
| no_dem | 0.612 | 0.523±0.010 (3) | 0.704 | 0.701±0.004 (2) | 0.613 | 0.592±0.014 (2) |
| no_ctx | 0.629 | 0.513±0.009 (3) | 0.697 | 0.649±0.005 (2) | 0.546 | 0.539±0.023 (2) |
| rgb_only | 0.464 | 0.422 (1) | 0.609 | 0.557 (1) | 0.476 | 0.413 (1) |
| ctx_only | 0.477 | 0.391 (1) | 0.700 | 0.681 (1) | 0.575 | 0.585 (1) |
| info_no_topo | 0.580 | 0.494±0.022 (3) | 0.662 | 0.606 (1) | 0.521 | 0.467 (1) |
| fusion_mean | 0.485 | 0.421±0.017 (3) | 0.703 | 0.686 (1) | 0.594 | 0.584 (1) |
| fusion_concat | 0.503 | 0.440±0.006 (3) | 0.701 | 0.683 (1) | 0.596 | 0.596 (1) |
| fusion_channelgate | 0.593 | 0.510 (1) | 0.703 | 0.700 (1) | 0.616 | 0.597 (1) |
| aux_only | 0.585 | 0.534±0.018 (3) | 0.707 | 0.704 (1) | 0.631 | 0.607 (1) |
| fm_loss_off | 0.636 | 0.538 (1) | 0.699 | 0.701 (1) | 0.618 | 0.591 (1) |
| no_geo | 0.598 | 0.534±0.020 (3) | 0.707 | 0.706 (1) | 0.606 | 0.592 (1) |
| no_vsmooth | running | - | running | 0.702 (1) | running | 0.604 (1) |
| bce_dice | queued | 0.551 (1) | queued | 0.704 (1) | queued | 0.601 (1) |
| tversky_sym | queued | 0.529 (1) | queued | 0.701 (1) | queued | 0.598 (1) |
| width24 | queued | 0.506 (1) | queued | 0.697 (1) | queued | 0.588 (1) |
| width64 | queued | 0.526 (1) | queued | 0.702 (1) | queued | 0.603 (1) |
| no_dem_slope | queued | 0.540 (1) | queued | 0.698 (1) | queued | 0.607 (1) |

## 12. The Sikkim (NE India) test set in depth

### 12.1 Why Sikkim, and where it came from
The title and abstract claim cross-regional segmentation, yet the submitted paper had no cross-region experiment.
For NE India I searched for publicly downloadable, expert-drawn landslide **polygons** (not points) and downloaded and checked each candidate (research log P1-data/03, P1-data/05):
* Sen12Landslides (75k polygons): 0 polygons inside NE India.
* NRSC Sikkim-2011 and Manipur Noney-2022: assessment reports only, no polygons.
* GSI Bhukosh: points only, on request.
* MTMS-HLD: semi-automatic masks, in Uttarakhand, not NE India.
* The only usable source was **Heijenk (2022), "Multi-temporal landslide inventory for southern Sikkim State, India", Zenodo record 8169506** (King's College London PhD): 255 expert polygons mapped visually on Google Earth and checked in a 12-day field campaign, East/South Sikkim (lon 88.07-88.89 E, lat 27.09-27.54 N), plus 185 points and 67 Cartosat polygons (not used).
  * 152 of the polygons are from the September 2011 Sikkim earthquake; about 25 are from 2015-2019; the rest are from 2002-2012.
  * Median area 5,000 m² (5th-95th percentile 908-53,830 m²); mostly debris, rock and translational slides.

### 12.2 How the chips were built (`crossregion/build_sikkim.py`)
* **Imagery:** Esri World Imagery Wayback, zoom 17 (about 1.06 m per pixel at 27.4 N), dated releases.
  * 687 chips come from the earliest available release (2014-12-03) and 27 from 2015-2019 releases.
  * Each polygon is shown on a release no older than its mapping year.
* **DEM:** Copernicus GLO-30 (Microsoft Planetary Computer), resampled to the chip grid.
* **Chips:** 256 x 256 px, normalised exactly like the Bijie pipeline (per-channel min-max), with streams RGB, DEM and RGB‖DEM.
* **Positives (238 chips):** centred on mapped polygons; the mask is every Heijenk polygon with mapping year <= release year, rasterised. Median landslide fraction 8.9 % of the chip, close to Bijie's 7.8 %.
* **Negatives (476 chips):** random inside the mapped extent, more than 300 m from any mapped polygon or point and at least 256 px from other chips.
* **Visibility QC:** pre-registered and model-blind, fixed before any model was run (log P4-crossregion/02). A positive chip is kept if Lab colour contrast between polygon and surrounding ring is >= 8, cloud fraction < 0.05, and 30 <= mean brightness <= 190. 56 of 238 positives pass. Results are always reported for all chips *and* for the QC subset.

### 12.3 Why there are no Sikkim training images
Sikkim is used purely as an **unseen test region**: 0 train, 0 validation, 714 test chips (238 with landslides, 476 without).
Every model is trained on Bijie (1,941 train / 554 val), and its threshold is frozen from Bijie validation.
That is what "zero-shot cross-region" means, and it is the only design in which a Sikkim score says something about transfer.
Training on part of Sikkim would turn it into an in-domain test on 238 noisy positives, small enough that the split would decide the result.
A few-shot fine-tuning protocol (train on a spatially separate block of Sikkim, test on the rest) is a possible second experiment and is not run yet.

### 12.4 What I expected
No numeric prediction was written down before the run. The qualitative expectation recorded on 2026-12-12 (log P4-crossregion/01-02) was a **large drop**, for four reasons.
1. **Label/image date gap:** the 2011 polygons are shown on 2014 imagery, by which time many scars had revegetated. Many chips show cloud, deep shadow or forest with no visible scar, and some polygons are offset by tens of metres.
2. **Sensor and resolution change:** Esri mosaic at 1.06 m versus Bijie's ~0.8 m TripleSat imagery.
3. **DEM change:** Copernicus 30 m versus Bijie's per-tile normalised DEM.
4. **Unmapped landslides inside the extent** count as false positives.

The design target (Part I, section 6) was that the model should keep "a clearly useful fraction" of in-domain performance, and that the ablations should rank the same way as in-domain.

### 12.5 What happened (pilot checkpoints, 3 seeds, `aux` mode)
* **Overall:** TriEncoderCFMNet full scores **F1 0.206 ± 0.012** (P 0.279, R 0.164, IoU 0.115). That is 40 % of its Bijie test F1 (0.516).
* **Detection versus outlining:**
  * Image-level AUROC is 0.70, so the model often finds *where* a landslide is.
  * On the visible-GT QC positives F1 is 0.39, so outlines are poor even when the scar is visible.
* **Threshold is not the cause:** the best threshold chosen on Sikkim itself gives only 0.229.
* **DEM dependence:** zeroing the DEM at test collapses the full model to 0.072. A model trained without the DEM stream (`no_dem`) holds 0.154. The trained model depends on the DEM source.
* **Ranking agrees with in-domain:** gated fusion (mean 0.157, concat 0.169, both p < 0.04) and topography (`info_no_topo` 0.155, p = 0.008) are the only components whose removal hurts significantly. RGB, DEM and context streams, the CFM branch and the geomorph loss are each indistinguishable from full.
* **Verdict:** the expectation of a large drop was right. A useful fraction is retained for *detection*, not for *segmentation*. The manuscript can claim "zero-shot transfer with substantial degradation", not "robust cross-regional segmentation".

### 12.6 Comparison with every baseline on Sikkim
The complete baseline-versus-ours tables (verification, in-domain test and Sikkim) are in **section 13**. The table below is the earlier snapshot of our own variants.
The 12 finished paper-regime ablations are also being evaluated on Sikkim.
The table is regenerated from the result files by `python tools/sikkim_comparison.py` → `tables/SIKKIM_COMPARISON.md`, and copied below when the runs finish.

| Model | Group | Seeds | Bijie test F1 | Sikkim P | Sikkim R | Sikkim F1 | F1 QC subset | F1 QC positives | Image AUROC | Transfer (Sikkim/Bijie) |
|:--|:--|--:|:--|:--|:--|:--|:--|:--|:--|:--|
| **TriEncoderCFMNet (full)** | ours, pilot regime | 3 | 0.516±0.008 | 0.279±0.004 | 0.164±0.017 | **0.206±0.012** | 0.240±0.019 | 0.393±0.032 | 0.703±0.014 | 0.40 |
| aux_only (no CFM) | ours, pilot | 3 | 0.534±0.018 | 0.266±0.015 | 0.155±0.018 | 0.195±0.011 | 0.235±0.002 | 0.397±0.023 | 0.684±0.008 | 0.37 |
| no_dem | ours, pilot | 3 | 0.523±0.010 | 0.266±0.013 | 0.151±0.020 | 0.192±0.019 | 0.198±0.007 | 0.344±0.012 | 0.672±0.015 | 0.37 |
| fusion_mean | ours, pilot | 3 | 0.421±0.017 | 0.218±0.005 | 0.123±0.010 | 0.157±0.009 | 0.147±0.003 | 0.290±0.009 | 0.690±0.003 | 0.37 |
| info_no_topo | ours, pilot | 3 | 0.494±0.022 | 0.248±0.004 | 0.113±0.007 | 0.155±0.007 | 0.192±0.009 | 0.315±0.019 | 0.640±0.023 | 0.31 |
| UNet, LinkNet, DeepLabV3(+), Transformer-UNet stand-in, Dual-Stream UNet, DiGATe | baselines | 3 each | running | | | | | | | |


## 13. Retrained baselines: verification, in-domain tests and Sikkim (auto-filled)

What this section answers, in order:
1. **13.1 Verification:** is each retrained baseline trained properly? Its best-epoch validation score in the manuscript's own metric is compared with the number printed in the manuscript (`paper_submission_bundle/*_best_validation_summary.csv`, the source of Tables 2 and 3).
   * Rule, fixed before any result: |difference| <= 0.03 F1 counts as reproduced, <= 0.06 as close, anything larger as not reproduced.
   * Not reproduced triggers a `--regime repo` rerun to separate a training problem from the protocol change.
   * Caveat: the manuscript numbers came from 100-epoch/batch-32 runs on different validation splits, so small differences are expected.
2. **13.2 In-domain tests:** baselines versus TriEncoderCFMNet on held-out test images (pooled metrics, threshold frozen from validation). For Landslide4Sense this includes the official 800-patch test set.
3. **13.3 Sikkim zero-shot:** every Bijie-trained model on the 714 Sikkim chips, in the same Accuracy / Precision / Recall / F1 / IoU format as the Bijie and Landslide4Sense tables.

The block between the markers is regenerated from the result files by `python tools/sync_ablation_doc.py`; rows marked "running" fill in as runs finish.

<!-- BEGIN AUTO:baselines -->
Training: manuscript-stated protocol (AdamW 3e-4, plateau 15, clip 1.0, batch 8, 150 ep Bijie / 200 ep L4S, best by val pooled F1 sweep); each model's own loss (Tversky 0.3/0.7), repo inputs and augmentation; split = the revision's 70/20/10 split (seed 42) shared with TriEncoderCFMNet.


### 13.1 Verification on Bijie: manuscript metric (best-epoch validation, per-image mean, threshold 0.5)

| Baseline | seeds | manuscript val F1 | retrained val F1 | diff | manuscript val IoU | retrained val IoU | retrained P / R | best epoch | verdict |
|:--|--:|:--|:--|--:|:--|:--|:--|:--|:--|
| UNet | 0 | 0.873 | running | | 0.842 | | | | |
| LinkNet | 1 | - | 0.733 | +nan | - | 0.733 | 1.000 / 0.733 | 1 | - |
| DeepLabV3+ (repo: DeepLabV3-R50) | 0 | 0.927 | running | | 0.899 | | | | |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 0 | 0.830-0.855 (6 rows) | running | | 0.798-0.825 | | | | |
| Dual-Stream UNet | 0 | 0.875 | running | | 0.843 | | | | |
| Dual-Stream Gated (DiGATe) | 0 | 0.897 | running | | 0.869 | | | | |
| **TriEncoderCFMNet full, retrained (paper regime)** | 0 | 0.817 | running | | 0.789 | | | | |

### 13.1 Verification on Landslide4Sense: manuscript metric (best-epoch validation, per-image mean, threshold 0.5)

| Baseline | seeds | manuscript val F1 | retrained val F1 | diff | manuscript val IoU | retrained val IoU | retrained P / R | best epoch | verdict |
|:--|--:|:--|:--|--:|:--|:--|:--|:--|:--|
| UNet | 0 | 0.680 | running | | 0.611 | | | | |
| LinkNet | 1 | 0.431 | 0.481 | +0.050 | 0.359 | 0.406 | 0.537 / 0.718 | 141 | close (<= 0.06) |
| DeepLabV3+ (repo: DeepLabV3-R50) | 0 | 0.710 | running | | 0.636 | | | | |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 0 | 0.603-0.632 (6 rows) | running | | 0.535-0.560 | | | | |
| Dual-Stream UNet | 0 | 0.656 | running | | 0.581 | | | | |
| Dual-Stream Gated (DiGATe) | 0 | 0.710 | running | | 0.634 | | | | |
| **TriEncoderCFMNet full, retrained (paper regime)** | 0 | 0.705 | running | | 0.632 | | | | |

### 13.2 Bijie held-out test: pooled metrics, threshold frozen from val

| Model | seeds | Accuracy | Precision | Recall | F1 | IoU |
|:--|--:|:--|:--|:--|:--|:--|
| UNet | 0 | running | | | | |
| LinkNet | 1 | 0.972 | 0.000 | 0.000 | **0.000** | 0.000 |
| DeepLabV3+ (repo: DeepLabV3-R50) | 0 | running | | | | |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 0 | running | | | | |
| Dual-Stream UNet | 0 | running | | | | |
| Dual-Stream Gated (DiGATe) | 0 | running | | | | |
| **TriEncoderCFMNet full (pilot regime)** | 3 | 0.972±0.001 | 0.499±0.010 | 0.535±0.007 | **0.516±0.008** | 0.348±0.008 |
| **TriEncoderCFMNet full (paper regime, retrained)** | 0 | running | | | | |
| TriEncoderCFMNet `no_ctx` (paper regime) | 1 | 0.980 | 0.641 | 0.617 | **0.629** | 0.459 |
| TriEncoderCFMNet `fm_loss_off` (paper regime) | 1 | 0.980 | 0.656 | 0.616 | **0.636** | 0.466 |
| TriEncoderCFMNet `aux_only` (paper regime) | 1 | 0.977 | 0.590 | 0.580 | **0.585** | 0.414 |
| TriEncoderCFMNet `no_geo` (paper regime) | 1 | 0.978 | 0.622 | 0.575 | **0.598** | 0.426 |

### 13.2 Landslide4Sense held-out test: pooled metrics, threshold frozen from val

| Model | seeds | Accuracy | Precision | Recall | F1 | IoU |
|:--|--:|:--|:--|:--|:--|:--|
| UNet | 0 | running | | | | |
| LinkNet | 1 | 0.973 | 0.488 | 0.657 | **0.560** | 0.389 |
| DeepLabV3+ (repo: DeepLabV3-R50) | 0 | running | | | | |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 0 | running | | | | |
| Dual-Stream UNet | 0 | running | | | | |
| Dual-Stream Gated (DiGATe) | 0 | running | | | | |
| **TriEncoderCFMNet full (pilot regime)** | 2 | 0.984±0.000 | 0.679±0.004 | 0.729±0.001 | **0.703±0.002** | 0.542±0.002 |
| **TriEncoderCFMNet full (paper regime, retrained)** | 0 | running | | | | |
| TriEncoderCFMNet `no_ctx` (paper regime) | 1 | 0.984 | 0.687 | 0.707 | **0.697** | 0.535 |
| TriEncoderCFMNet `fm_loss_off` (paper regime) | 1 | 0.984 | 0.668 | 0.734 | **0.699** | 0.538 |
| TriEncoderCFMNet `aux_only` (paper regime) | 1 | 0.984 | 0.670 | 0.748 | **0.707** | 0.546 |
| TriEncoderCFMNet `no_geo` (paper regime) | 1 | 0.984 | 0.681 | 0.735 | **0.707** | 0.547 |

### 13.2 Landslide4Sense official 800-patch test: pooled metrics, threshold frozen from val

| Model | seeds | Accuracy | Precision | Recall | F1 | IoU |
|:--|--:|:--|:--|:--|:--|:--|
| UNet | 0 | running | | | | |
| LinkNet | 1 | 0.979 | 0.444 | 0.468 | **0.455** | 0.295 |
| DeepLabV3+ (repo: DeepLabV3-R50) | 0 | running | | | | |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 0 | running | | | | |
| Dual-Stream UNet | 0 | running | | | | |
| Dual-Stream Gated (DiGATe) | 0 | running | | | | |
| **TriEncoderCFMNet full (pilot regime)** | 2 | 0.984±0.000 | 0.566±0.005 | 0.648±0.022 | **0.604±0.007** | 0.433±0.007 |
| **TriEncoderCFMNet full (paper regime, retrained)** | 0 | running | | | | |
| TriEncoderCFMNet `no_ctx` (paper regime) | 1 | 0.985 | 0.623 | 0.485 | **0.546** | 0.375 |
| TriEncoderCFMNet `fm_loss_off` (paper regime) | 1 | 0.984 | 0.570 | 0.675 | **0.618** | 0.447 |
| TriEncoderCFMNet `aux_only` (paper regime) | 1 | 0.986 | 0.625 | 0.638 | **0.631** | 0.461 |
| TriEncoderCFMNet `no_geo` (paper regime) | 1 | 0.985 | 0.599 | 0.614 | **0.606** | 0.435 |

### 13.3 Sikkim (NE India) zero-shot, all 714 chips: trained on Bijie, threshold frozen from Bijie val, pooled metrics

| Model | seeds | Accuracy | Precision | Recall | F1 | IoU | F1 QC subset | F1 QC positives | image AUROC |
|:--|--:|:--|:--|:--|:--|:--|:--|:--|:--|
| UNet | 0 | running | | | | | | | |
| LinkNet | 1 | 0.944 | 0.000 | 0.000 | **0.000** | 0.000 | 0.000 | 0.000 | 0.524 |
| DeepLabV3+ (repo: DeepLabV3-R50) | 0 | running | | | | | | | |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 0 | running | | | | | | | |
| Dual-Stream UNet | 0 | running | | | | | | | |
| Dual-Stream Gated (DiGATe) | 0 | running | | | | | | | |
| **TriEncoderCFMNet full (pilot regime)** | 3 | 0.930±0.002 | 0.279±0.004 | 0.164±0.017 | **0.206±0.012** | 0.115±0.008 | 0.240±0.019 | 0.393±0.032 | 0.703±0.014 |
| **TriEncoderCFMNet full (paper regime, retrained)** | 0 | running | | | | | | | |
| TriEncoderCFMNet `no_ctx` (paper regime) | 1 | 0.924 | 0.258 | 0.201 | **0.226** | 0.127 | 0.198 | 0.367 | 0.719 |
| TriEncoderCFMNet `fm_loss_off` (paper regime) | 1 | 0.919 | 0.236 | 0.204 | **0.219** | 0.123 | 0.201 | 0.417 | 0.711 |
| TriEncoderCFMNet `aux_only` (paper regime) | 1 | 0.931 | 0.285 | 0.165 | **0.209** | 0.117 | 0.209 | 0.352 | 0.714 |
| TriEncoderCFMNet `no_geo` (paper regime) | 1 | 0.925 | 0.241 | 0.163 | **0.195** | 0.108 | 0.208 | 0.387 | 0.716 |
| TriEncoderCFMNet `no_dem` (paper regime) | 1 | 0.924 | 0.247 | 0.182 | **0.210** | 0.117 | 0.179 | 0.365 | 0.674 |
| TriEncoderCFMNet `no_rgb` (paper regime) | 1 | 0.932 | 0.291 | 0.159 | **0.206** | 0.115 | 0.207 | 0.336 | 0.714 |
<!-- END AUTO:baselines -->

## 14. Every run, every metric (auto-filled)

This section answers "what is each number, for each run". Every finished run is listed with all twelve metric columns of section M: in-domain tests (Bijie, Landslide4Sense split test and official test), every Sikkim subset, the DEM-off test and the inference modes.
* **First row of every table:** what a convincing paper needs, labelled *Expected (good paper)*. Its sources are listed in 14.1.
* **Unfinished runs:** shown as `pending`, so the empty table already says what will be measured.
* **Regenerate:** run `python tools/sync_ablation_doc.py`. It also writes `tables/ALL_METRICS.md`.

<!-- BEGIN AUTO:metrics -->
<!-- generated by tools/all_metrics.py; do not edit by hand -->

Every number in this section is read from a `result.json` / Sikkim JSON file; nothing is typed in. Metric definitions are in section M. Rows with more than one seed show mean±sd across seeds (sample sd). "pending" = the run has not finished yet; the row fills in when `python tools/sync_ablation_doc.py` is re-run.


### 14.1 Where every expected value comes from

| Expected value | Source |
|:--|:--|
| Accuracy floor | computed from the data: accuracy of a model that predicts no landslide anywhere (background-pixel share of the split). Bijie test 0.972, Sikkim 0.944. An accuracy close to this floor means nothing was detected (LinkNet on Bijie: accuracy 0.972 with F1 0.000). |
| L4S F1 >= 0.70, P >= 0.70 | Ghorbanzadeh et al. 2022 (Landslide4Sense paper, Table I, hold-out patches): U-Net P 0.799 / R 0.622 / F1 0.699, ResU-Net F1 0.717, DeepLab-v3+ 0.658, LinkNet 0.669. |
| Image sensitivity / specificity / AUROC | the manuscript's own presence-detection table (validation): L4S 0.905 / 0.875 / 0.909, Bijie 0.955 / 0.878 / 0.956. A test-set value well below means the validation number does not generalise. |
| Bijie pooled F1 >= 0.64 | no peer-reviewed pooled Bijie test number has been read (Ji et al. 2020 is not available to us); 0.64 is the best paper-regime ablation (`fm_loss_off` 0.636). The full model must beat its own ablations, and every retrained baseline, to support its claims. |
| Sikkim F1 >= 0.5 x Bijie test F1, AUROC >= 0.80 | our own target for "retains a clearly useful fraction" (Part I, section 6). No published benchmark exists for this test set. The 0.5 ratio was written down on 2026-12-13, after the pilot Sikkim results, so it is a reporting threshold, not a pre-registered prediction. |
| CI half-width | a 95 % bootstrap CI (1000 resamples of test images) narrower than the gap being claimed; if CIs overlap, "better" cannot be claimed. |
| Threshold mid-range | a threshold of 0.01 or 0.95 chosen on validation means the probabilities are badly calibrated or the model collapsed. |

### 14.2 Verification of training against the manuscript (validation, manuscript metric)


#### 14.2 a. Verification on Bijie: manuscript metric, best-epoch validation

Same metric as the manuscript tables (per-image ratios with eps 1e-6, averaged per batch; threshold 0.5 for baselines as in the baseline scripts, 0.6 for TriEncoderCFMNet as in `train.py`). Verdict: |dF1| <= 0.03 reproduced, <= 0.06 close, otherwise not reproduced.

| Manuscript row | Manuscript: best ep | Accuracy | Precision | Recall | F1 | IoU | Retrained: seeds | best ep | Accuracy | Precision | Recall | F1 | IoU | dF1 | Verdict |
|:--|--:|:--|:--|:--|:--|:--|--:|:--|:--|:--|:--|:--|:--|--:|:--|
| *Expected (good paper)* | - | - | - | - | - | - | - | - | *within 0.03 of manuscript* | *within 0.03* | *within 0.03* | *within 0.03* | *within 0.03* | *<= 0.03* | *reproduced* |
| UNet | 79 | 0.987 | 0.891 | 0.933 | 0.873 | 0.842 | 0 | pending | | | | | | | |
| DeepLabV3+ | 92 | 0.989 | 0.929 | 0.966 | 0.927 | 0.899 | 0 | pending | | | | | | | |
| TransUNet | 89 | 0.983 | 0.889 | 0.908 | 0.845 | 0.815 | 0 | pending | | | | | | | |
| ShapeFormer | 86 | 0.984 | 0.892 | 0.899 | 0.840 | 0.810 | 0 | pending | | | | | | | |
| RMAU-Net | 77 | 0.981 | 0.859 | 0.924 | 0.830 | 0.798 | 0 | pending | | | | | | | |
| DEP-UNet | 96 | 0.982 | 0.850 | 0.934 | 0.831 | 0.799 | 0 | pending | | | | | | | |
| EMR-HRNet | 89 | 0.983 | 0.903 | 0.905 | 0.846 | 0.818 | 0 | pending | | | | | | | |
| GMNet | 75 | 0.983 | 0.900 | 0.909 | 0.855 | 0.825 | 0 | pending | | | | | | | |
| Dual-Stream UNet | 58 | 0.986 | 0.902 | 0.928 | 0.875 | 0.843 | 0 | pending | | | | | | | |
| Dual-Stream Gated | 99 | 0.988 | 0.928 | 0.929 | 0.897 | 0.869 | 0 | pending | | | | | | | |
| TriEncoderCFMNet | 112 | 0.981 | 0.885 | 0.864 | 0.817 | 0.789 | 0 | pending | | | | | | | |
| LinkNet | not in manuscript table | - | - | - | - | - | 1 | 1 | 0.974 | 1.000 | 0.733 | **0.733** | 0.733 | - | nothing to verify against |

#### 14.2 b. Verification on Landslide4Sense: manuscript metric, best-epoch validation

Same metric as the manuscript tables (per-image ratios with eps 1e-6, averaged per batch; threshold 0.5 for baselines as in the baseline scripts, 0.6 for TriEncoderCFMNet as in `train.py`). Verdict: |dF1| <= 0.03 reproduced, <= 0.06 close, otherwise not reproduced.

| Manuscript row | Manuscript: best ep | Accuracy | Precision | Recall | F1 | IoU | Retrained: seeds | best ep | Accuracy | Precision | Recall | F1 | IoU | dF1 | Verdict |
|:--|--:|:--|:--|:--|:--|:--|--:|:--|:--|:--|:--|:--|:--|--:|:--|
| *Expected (good paper)* | - | - | - | - | - | - | - | - | *within 0.03 of manuscript* | *within 0.03* | *within 0.03* | *within 0.03* | *within 0.03* | *<= 0.03* | *reproduced* |
| UNet | 93 | 0.984 | 0.795 | 0.719 | 0.680 | 0.611 | 0 | pending | | | | | | | |
| LinkNet | 99 | 0.973 | 0.487 | 0.735 | 0.431 | 0.359 | 1 | 141 | 0.979 | 0.537 | 0.718 | **0.481** | 0.406 | +0.050 | close |
| DeepLabV3+ | 85 | 0.984 | 0.789 | 0.749 | 0.710 | 0.636 | 0 | pending | | | | | | | |
| TransUNet | 92 | 0.976 | 0.714 | 0.750 | 0.619 | 0.551 | 0 | pending | | | | | | | |
| ShapeFormer | 95 | 0.975 | 0.675 | 0.802 | 0.632 | 0.560 | 0 | pending | | | | | | | |
| RMAU-Net | 83 | 0.977 | 0.691 | 0.756 | 0.618 | 0.548 | 0 | pending | | | | | | | |
| DEP-UNet | 82 | 0.977 | 0.669 | 0.770 | 0.603 | 0.535 | 0 | pending | | | | | | | |
| EMR-HRNet | 94 | 0.975 | 0.674 | 0.784 | 0.627 | 0.557 | 0 | pending | | | | | | | |
| GMNet | 79 | 0.978 | 0.669 | 0.779 | 0.616 | 0.545 | 0 | pending | | | | | | | |
| Dual-Stream UNet | 95 | 0.986 | 0.713 | 0.779 | 0.656 | 0.581 | 0 | pending | | | | | | | |
| Dual-Stream Gated | 23 | 0.987 | 0.829 | 0.730 | 0.710 | 0.634 | 0 | pending | | | | | | | |
| TriEncoderCFMNet | 111 | 0.986 | 0.810 | 0.743 | 0.705 | 0.632 | 0 | pending | | | | | | | |

### 14.3 Bijie held-out test (278 images: 77 with landslides, 201 without)


#### 14.3 a. Bijie test, all models, pooled pixel metrics, threshold frozen from validation

Checkpoint and threshold chosen on the 554 validation images only; the test images are used once.

| Model | Seeds | Accuracy | Precision | Recall | F1 | IoU | F1 95% CI | F1 per landslide image | Image sensitivity | Image specificity | Image AUROC | Threshold | Best epoch / epochs |
|:--|--:|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| *Expected (good paper)* | - | *> 0.972 (predict-nothing floor)* | *>= 0.60* | *>= 0.60* | *>= 0.64 and > best baseline* | *>= 0.47* | *half-width <= 0.05; no overlap with best baseline* | *>= 0.55* | *>= 0.95 (ms val 0.955)* | *>= 0.88 (ms val 0.878)* | *>= 0.95 (ms val 0.956)* | *mid-range 0.2-0.8* | *converged before budget* |
| ***Paper regime*** (manuscript settings) | | | | | | | | | | | | | |
| UNet (baseline) | 0 | pending (training) | | | | | | | | | | | |
| LinkNet (baseline) | 1 | 0.972 | 0.000 | 0.000 | **0.000** | 0.000 | [0.000, 0.000] | 0.000 | 0.000 | 1.000 | 0.643 | 0.010 | 1/150 |
| DeepLabV3+ (repo: DeepLabV3-R50) (baseline) | 0 | pending (training) | | | | | | | | | | | |
| Transformer-UNet stand-in (baseline) | 0 | pending (training) | | | | | | | | | | | |
| Dual-Stream UNet (baseline) | 0 | pending (training) | | | | | | | | | | | |
| Dual-Stream Gated (DiGATe) (baseline) | 0 | pending (training) | | | | | | | | | | | |
| **TriEncoderCFMNet full (ours)** | 0 | pending (training) | | | | | | | | | | | |
| w/o RGB stream `no_rgb` | 1 | 0.979 | 0.629 | 0.561 | **0.593** | 0.421 | [0.517, 0.660] | 0.526 | 0.909 | 0.791 | 0.928 | 0.010 | 96/150 |
| w/o DEM stream `no_dem` | 1 | 0.979 | 0.618 | 0.607 | **0.612** | 0.441 | [0.539, 0.672] | 0.559 | 0.870 | 0.851 | 0.917 | 0.125 | 93/150 |
| w/o context stream `no_ctx` | 1 | 0.980 | 0.641 | 0.617 | **0.629** | 0.459 | [0.558, 0.687] | 0.565 | 0.883 | 0.806 | 0.921 | 0.200 | 138/150 |
| RGB stream only `rgb_only` | 1 | 0.970 | 0.459 | 0.468 | **0.464** | 0.302 | [0.385, 0.532] | 0.471 | 0.987 | 0.557 | 0.909 | 0.050 | 101/150 |
| context stream only `ctx_only` | 1 | 0.970 | 0.461 | 0.493 | **0.477** | 0.313 | [0.400, 0.543] | 0.510 | 0.935 | 0.567 | 0.858 | 0.100 | 122/150 |
| no topography anywhere `info_no_topo` | 1 | 0.978 | 0.620 | 0.545 | **0.580** | 0.409 | [0.499, 0.655] | 0.555 | 0.948 | 0.836 | 0.935 | 0.375 | 133/150 |
| mean fusion `fusion_mean` | 1 | 0.970 | 0.468 | 0.503 | **0.485** | 0.320 | [0.420, 0.544] | 0.506 | 0.935 | 0.493 | 0.887 | 0.350 | 103/150 |
| concat fusion `fusion_concat` | 1 | 0.973 | 0.512 | 0.493 | **0.503** | 0.336 | [0.425, 0.569] | 0.512 | 0.961 | 0.532 | 0.894 | 0.125 | 124/150 |
| channel-gate fusion `fusion_channelgate` | 1 | 0.975 | 0.550 | 0.643 | **0.593** | 0.421 | [0.519, 0.660] | 0.566 | 0.922 | 0.816 | 0.930 | 0.775 | 149/150 |
| no CFM branch (aux head only) `aux_only` | 1 | 0.977 | 0.590 | 0.580 | **0.585** | 0.414 | [0.501, 0.659] | 0.540 | 0.896 | 0.761 | 0.923 | 0.050 | 137/150 |
| CFM loss off `fm_loss_off` | 1 | 0.980 | 0.656 | 0.616 | **0.636** | 0.466 | [0.560, 0.700] | 0.566 | 0.870 | 0.796 | 0.928 | 0.050 | 142/150 |
| no geomorph loss `no_geo` | 1 | 0.978 | 0.622 | 0.575 | **0.598** | 0.426 | [0.521, 0.664] | 0.549 | 0.870 | 0.811 | 0.908 | 0.030 | 88/150 |
| no velocity smoothness `no_vsmooth` | 1 | 0.980 | 0.652 | 0.614 | **0.633** | 0.463 | [0.557, 0.696] | 0.582 | 0.883 | 0.761 | 0.917 | 0.175 | 133/150 |
| BCE+Dice loss `bce_dice` | 1 | 0.978 | 0.615 | 0.563 | **0.588** | 0.416 | [0.511, 0.654] | 0.538 | 0.922 | 0.836 | 0.940 | 0.300 | 58/150 |
| Tversky 0.5/0.5 `tversky_sym` | 0 | pending (queued) | | | | | | | | | | | |
| width 24 `width24` | 0 | pending (queued) | | | | | | | | | | | |
| width 64 `width64` | 0 | pending (queued) | | | | | | | | | | | |
| DEM without slope `no_dem_slope` | 0 | pending (queued) | | | | | | | | | | | |
| ***Pilot regime*** (40 ep, bs 32, FP16) | | | | | | | | | | | | | |
| **TriEncoderCFMNet full (ours)** | 3 | 0.972±0.001 | 0.499±0.010 | 0.535±0.007 | **0.516±0.008** | 0.348±0.008 | [0.439, 0.583] (seed mean) | 0.505±0.009 | 0.909±0.039 | 0.723±0.006 | 0.908±0.011 | 0.200±0.156 | 32/40, 40/40, 40/40 |
| w/o RGB stream `no_rgb` | 3 | 0.973±0.001 | 0.514±0.022 | 0.523±0.044 | **0.518±0.033** | 0.350±0.030 | [0.443, 0.587] (seed mean) | 0.477±0.024 | 0.835±0.015 | 0.746±0.026 | 0.879±0.007 | 0.093±0.055 | 30/40, 35/40, 40/40 |
| w/o DEM stream `no_dem` | 3 | 0.973±0.001 | 0.508±0.011 | 0.538±0.009 | **0.523±0.010** | 0.354±0.009 | [0.450, 0.588] (seed mean) | 0.512±0.004 | 0.900±0.042 | 0.697±0.040 | 0.903±0.012 | 0.300±0.284 | 31/40, 39/40, 37/40 |
| w/o context stream `no_ctx` | 3 | 0.971±0.002 | 0.480±0.027 | 0.554±0.016 | **0.513±0.009** | 0.345±0.008 | [0.439, 0.581] (seed mean) | 0.512±0.010 | 0.892±0.030 | 0.725±0.028 | 0.902±0.012 | 0.258±0.088 | 39/40, 39/40, 35/40 |
| RGB stream only `rgb_only` | 1 | 0.965 | 0.390 | 0.459 | **0.422** | 0.267 | [0.347, 0.493] | 0.444 | 0.961 | 0.468 | 0.896 | 0.300 | 39/40 |
| context stream only `ctx_only` | 1 | 0.964 | 0.371 | 0.414 | **0.391** | 0.243 | [0.320, 0.460] | 0.459 | 0.909 | 0.502 | 0.877 | 0.625 | 39/40 |
| no topography anywhere `info_no_topo` | 3 | 0.971±0.002 | 0.481±0.028 | 0.509±0.024 | **0.494±0.022** | 0.329±0.019 | [0.415, 0.568] (seed mean) | 0.477±0.014 | 0.853±0.052 | 0.706±0.096 | 0.876±0.018 | 0.165±0.186 | 40/40, 36/40, 38/40 |
| mean fusion `fusion_mean` | 3 | 0.964±0.002 | 0.383±0.022 | 0.468±0.008 | **0.421±0.017** | 0.267±0.013 | [0.353, 0.486] (seed mean) | 0.476±0.025 | 0.939±0.020 | 0.481±0.053 | 0.897±0.006 | 0.175±0.075 | 37/40, 37/40, 40/40 |
| concat fusion `fusion_concat` | 3 | 0.967±0.001 | 0.417±0.009 | 0.465±0.003 | **0.440±0.006** | 0.282±0.005 | [0.371, 0.503] (seed mean) | 0.483±0.006 | 0.944±0.027 | 0.489±0.039 | 0.885±0.020 | 0.375±0.421 | 40/40, 40/40, 37/40 |
| channel-gate fusion `fusion_channelgate` | 1 | 0.972 | 0.498 | 0.522 | **0.510** | 0.342 | [0.439, 0.573] | 0.495 | 0.896 | 0.701 | 0.891 | 0.020 | 32/40 |
| no CFM branch (aux head only) `aux_only` | 3 | 0.974±0.001 | 0.535±0.017 | 0.533±0.021 | **0.534±0.018** | 0.364±0.016 | [0.459, 0.599] (seed mean) | 0.505±0.009 | 0.879±0.015 | 0.748±0.024 | 0.899±0.009 | 0.083±0.038 | 40/40, 39/40, 39/40 |
| CFM loss off `fm_loss_off` | 1 | 0.974 | 0.534 | 0.543 | **0.538** | 0.368 | [0.462, 0.608] | 0.501 | 0.870 | 0.761 | 0.902 | 0.625 | 32/40 |
| no geomorph loss `no_geo` | 3 | 0.974±0.001 | 0.532±0.021 | 0.536±0.019 | **0.534±0.020** | 0.364±0.018 | [0.456, 0.601] (seed mean) | 0.510±0.015 | 0.866±0.033 | 0.748±0.043 | 0.913±0.010 | 0.250±0.152 | 32/40, 40/40, 38/40 |
| no velocity smoothness `no_vsmooth` | 0 | not run | | | | | | | | | | | |
| BCE+Dice loss `bce_dice` | 1 | 0.974 | 0.529 | 0.575 | **0.551** | 0.380 | [0.482, 0.616] | 0.532 | 0.922 | 0.786 | 0.938 | 0.400 | 32/40 |
| Tversky 0.5/0.5 `tversky_sym` | 1 | 0.973 | 0.506 | 0.554 | **0.529** | 0.360 | [0.454, 0.598] | 0.501 | 0.857 | 0.781 | 0.909 | 0.400 | 36/40 |
| width 24 `width24` | 1 | 0.973 | 0.511 | 0.502 | **0.506** | 0.339 | [0.431, 0.575] | 0.458 | 0.831 | 0.796 | 0.892 | 0.275 | 38/40 |
| width 64 `width64` | 1 | 0.973 | 0.518 | 0.535 | **0.526** | 0.357 | [0.452, 0.592] | 0.507 | 0.831 | 0.741 | 0.903 | 0.250 | 37/40 |
| DEM without slope `no_dem_slope` | 1 | 0.974 | 0.531 | 0.551 | **0.540** | 0.370 | [0.476, 0.598] | 0.531 | 0.935 | 0.692 | 0.921 | 0.150 | 38/40 |

### 14.4 Landslide4Sense held-out split test (379 patches, 70/20/10 split, seed 42)


#### 14.4 a. L4S split test, all models

Same protocol as 14.3. The split test comes from the same 3,799 labelled patches as training.

| Model | Seeds | Accuracy | Precision | Recall | F1 | IoU | F1 95% CI | F1 per landslide image | Image sensitivity | Image specificity | Image AUROC | Threshold | Best epoch / epochs |
|:--|--:|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| *Expected (good paper)* | - | *> 0.974 (predict-nothing floor)* | *>= 0.70* | *>= 0.65* | *>= 0.70 (U-Net 0.699 / ResU-Net 0.717, L4S paper)* | *>= 0.54* | *half-width <= 0.03* | *>= 0.55* | *>= 0.90 (ms val 0.905)* | *>= 0.87 (ms val 0.875)* | *>= 0.91 (ms val 0.909)* | *mid-range 0.2-0.8* | *converged before budget* |
| ***Paper regime*** (manuscript settings) | | | | | | | | | | | | | |
| UNet (baseline) | 0 | pending (training) | | | | | | | | | | | |
| LinkNet (baseline) | 1 | 0.973 | 0.488 | 0.657 | **0.560** | 0.389 | [0.515, 0.602] | 0.488 | 0.973 | 0.436 | 0.670 | 0.950 | 194/200 |
| DeepLabV3+ (repo: DeepLabV3-R50) (baseline) | 0 | pending (training) | | | | | | | | | | | |
| Transformer-UNet stand-in (baseline) | 0 | pending (training) | | | | | | | | | | | |
| Dual-Stream UNet (baseline) | 0 | pending (training) | | | | | | | | | | | |
| Dual-Stream Gated (DiGATe) (baseline) | 0 | pending (training) | | | | | | | | | | | |
| **TriEncoderCFMNet full (ours)** | 0 | pending (training) | | | | | | | | | | | |
| w/o RGB stream `no_rgb` | 1 | 0.984 | 0.677 | 0.726 | **0.700** | 0.539 | [0.662, 0.731] | 0.555 | 0.892 | 0.763 | 0.887 | 0.050 | 188/200 |
| w/o DEM stream `no_dem` | 1 | 0.984 | 0.679 | 0.732 | **0.704** | 0.544 | [0.672, 0.732] | 0.542 | 0.879 | 0.788 | 0.904 | 0.125 | 136/200 |
| w/o context stream `no_ctx` | 1 | 0.984 | 0.687 | 0.707 | **0.697** | 0.535 | [0.665, 0.724] | 0.543 | 0.906 | 0.763 | 0.884 | 0.425 | 194/200 |
| RGB stream only `rgb_only` | 1 | 0.979 | 0.587 | 0.634 | **0.609** | 0.438 | [0.571, 0.644] | 0.517 | 0.982 | 0.519 | 0.870 | 0.020 | 171/200 |
| context stream only `ctx_only` | 1 | 0.984 | 0.681 | 0.719 | **0.700** | 0.538 | [0.664, 0.728] | 0.575 | 0.933 | 0.692 | 0.887 | 0.050 | 198/200 |
| no topography anywhere `info_no_topo` | 1 | 0.981 | 0.617 | 0.714 | **0.662** | 0.495 | [0.618, 0.701] | 0.525 | 0.906 | 0.724 | 0.864 | 0.075 | 193/200 |
| mean fusion `fusion_mean` | 1 | 0.984 | 0.682 | 0.725 | **0.703** | 0.542 | [0.669, 0.731] | 0.568 | 0.942 | 0.667 | 0.903 | 0.020 | 188/200 |
| concat fusion `fusion_concat` | 1 | 0.984 | 0.669 | 0.735 | **0.701** | 0.539 | [0.665, 0.729] | 0.574 | 0.955 | 0.673 | 0.875 | 0.075 | 105/200 |
| channel-gate fusion `fusion_channelgate` | 1 | 0.984 | 0.686 | 0.721 | **0.703** | 0.542 | [0.670, 0.732] | 0.560 | 0.897 | 0.737 | 0.878 | 0.350 | 161/200 |
| no CFM branch (aux head only) `aux_only` | 1 | 0.984 | 0.670 | 0.748 | **0.707** | 0.546 | [0.672, 0.738] | 0.558 | 0.901 | 0.737 | 0.909 | 0.100 | 166/200 |
| CFM loss off `fm_loss_off` | 1 | 0.984 | 0.668 | 0.734 | **0.699** | 0.538 | [0.664, 0.731] | 0.563 | 0.924 | 0.718 | 0.890 | 0.125 | 81/200 |
| no geomorph loss `no_geo` | 1 | 0.984 | 0.681 | 0.735 | **0.707** | 0.547 | [0.673, 0.737] | 0.551 | 0.888 | 0.763 | 0.898 | 0.150 | 125/200 |
| no velocity smoothness `no_vsmooth` | 0 | pending (queued) | | | | | | | | | | | |
| BCE+Dice loss `bce_dice` | 0 | pending (queued) | | | | | | | | | | | |
| Tversky 0.5/0.5 `tversky_sym` | 0 | pending (queued) | | | | | | | | | | | |
| width 24 `width24` | 0 | pending (queued) | | | | | | | | | | | |
| width 64 `width64` | 0 | pending (queued) | | | | | | | | | | | |
| DEM without slope `no_dem_slope` | 0 | pending (queued) | | | | | | | | | | | |
| ***Pilot regime*** (40 ep, bs 32, FP16) | | | | | | | | | | | | | |
| **TriEncoderCFMNet full (ours)** | 2 | 0.984±0.000 | 0.679±0.004 | 0.729±0.001 | **0.703±0.002** | 0.542±0.002 | [0.673, 0.731] (seed mean) | 0.543±0.003 | 0.908±0.003 | 0.760±0.023 | 0.899±0.002 | 0.125±0.071 | 35/40, 39/40 |
| w/o RGB stream `no_rgb` | 2 | 0.984±0.000 | 0.668±0.007 | 0.729±0.000 | **0.697±0.004** | 0.535±0.005 | [0.665, 0.726] (seed mean) | 0.543±0.001 | 0.910±0.013 | 0.740±0.068 | 0.896±0.010 | 0.138±0.053 | 30/40, 29/39 |
| w/o DEM stream `no_dem` | 2 | 0.984±0.000 | 0.669±0.010 | 0.737±0.005 | **0.701±0.004** | 0.540±0.004 | [0.670, 0.729] (seed mean) | 0.550±0.003 | 0.928±0.000 | 0.728±0.023 | 0.902±0.003 | 0.062±0.018 | 33/40, 34/40 |
| w/o context stream `no_ctx` | 2 | 0.981±0.000 | 0.621±0.011 | 0.679±0.001 | **0.649±0.005** | 0.480±0.006 | [0.607, 0.684] (seed mean) | 0.526±0.007 | 0.939±0.016 | 0.571±0.063 | 0.870±0.001 | 0.087±0.053 | 37/40, 40/40 |
| RGB stream only `rgb_only` | 1 | 0.973 | 0.492 | 0.643 | **0.557** | 0.386 | [0.513, 0.597] | 0.488 | 0.973 | 0.385 | 0.831 | 0.075 | 39/40 |
| context stream only `ctx_only` | 1 | 0.982 | 0.647 | 0.718 | **0.681** | 0.516 | [0.646, 0.711] | 0.549 | 0.937 | 0.647 | 0.887 | 0.125 | 39/40 |
| no topography anywhere `info_no_topo` | 1 | 0.976 | 0.531 | 0.707 | **0.606** | 0.435 | [0.559, 0.648] | 0.502 | 0.951 | 0.519 | 0.857 | 0.050 | 38/40 |
| mean fusion `fusion_mean` | 1 | 0.983 | 0.651 | 0.724 | **0.686** | 0.522 | [0.649, 0.715] | 0.557 | 0.937 | 0.686 | 0.882 | 0.150 | 35/40 |
| concat fusion `fusion_concat` | 1 | 0.982 | 0.643 | 0.729 | **0.683** | 0.519 | [0.648, 0.713] | 0.558 | 0.960 | 0.615 | 0.889 | 0.225 | 32/40 |
| channel-gate fusion `fusion_channelgate` | 1 | 0.984 | 0.667 | 0.737 | **0.700** | 0.538 | [0.667, 0.727] | 0.541 | 0.897 | 0.737 | 0.900 | 0.275 | 35/40 |
| no CFM branch (aux head only) `aux_only` | 1 | 0.984 | 0.672 | 0.738 | **0.704** | 0.543 | [0.673, 0.730] | 0.556 | 0.915 | 0.744 | 0.894 | 0.275 | 40/40 |
| CFM loss off `fm_loss_off` | 1 | 0.984 | 0.672 | 0.733 | **0.701** | 0.540 | [0.671, 0.729] | 0.546 | 0.901 | 0.731 | 0.897 | 0.100 | 40/40 |
| no geomorph loss `no_geo` | 1 | 0.984 | 0.685 | 0.727 | **0.706** | 0.545 | [0.674, 0.733] | 0.547 | 0.910 | 0.737 | 0.892 | 0.100 | 38/40 |
| no velocity smoothness `no_vsmooth` | 1 | 0.984 | 0.673 | 0.734 | **0.702** | 0.541 | [0.671, 0.730] | 0.541 | 0.910 | 0.763 | 0.901 | 0.100 | 40/40 |
| BCE+Dice loss `bce_dice` | 1 | 0.984 | 0.667 | 0.745 | **0.704** | 0.543 | [0.673, 0.731] | 0.561 | 0.928 | 0.705 | 0.922 | 0.350 | 40/40 |
| Tversky 0.5/0.5 `tversky_sym` | 1 | 0.984 | 0.672 | 0.733 | **0.701** | 0.540 | [0.669, 0.729] | 0.538 | 0.888 | 0.776 | 0.897 | 0.800 | 38/40 |
| width 24 `width24` | 1 | 0.983 | 0.663 | 0.735 | **0.697** | 0.535 | [0.666, 0.724] | 0.555 | 0.928 | 0.679 | 0.899 | 0.200 | 32/40 |
| width 64 `width64` | 1 | 0.984 | 0.663 | 0.745 | **0.702** | 0.541 | [0.668, 0.731] | 0.558 | 0.919 | 0.731 | 0.890 | 0.300 | 37/40 |
| DEM without slope `no_dem_slope` | 1 | 0.983 | 0.665 | 0.736 | **0.698** | 0.537 | [0.667, 0.725] | 0.546 | 0.919 | 0.705 | 0.900 | 0.175 | 33/40 |

### 14.5 Landslide4Sense official test (800 patches, never used for training or selection)


#### 14.5 a. L4S official 800-patch test, all models

The strongest in-domain test in this revision: the official competition test set, threshold frozen from the split validation.

| Model | Seeds | Accuracy | Precision | Recall | F1 | IoU | F1 95% CI | F1 per landslide image | Image sensitivity | Image specificity | Image AUROC | Threshold | Best epoch / epochs |
|:--|--:|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| *Expected (good paper)* | - | *> 0.981 (predict-nothing floor)* | *>= 0.70* | *>= 0.65* | *>= 0.70 (U-Net 0.699 / ResU-Net 0.717, L4S paper)* | *>= 0.54* | *half-width <= 0.03* | *>= 0.55* | *>= 0.90 (ms val 0.905)* | *>= 0.87 (ms val 0.875)* | *>= 0.91 (ms val 0.909)* | *mid-range 0.2-0.8* | *converged before budget* |
| ***Paper regime*** (manuscript settings) | | | | | | | | | | | | | |
| UNet (baseline) | 0 | pending (training) | | | | | | | | | | | |
| LinkNet (baseline) | 1 | 0.979 | 0.444 | 0.468 | **0.455** | 0.295 | [0.417, 0.495] | 0.400 | 0.896 | 0.322 | 0.603 | 0.950 | 194/200 |
| DeepLabV3+ (repo: DeepLabV3-R50) (baseline) | 0 | pending (training) | | | | | | | | | | | |
| Transformer-UNet stand-in (baseline) | 0 | pending (training) | | | | | | | | | | | |
| Dual-Stream UNet (baseline) | 0 | pending (training) | | | | | | | | | | | |
| Dual-Stream Gated (DiGATe) (baseline) | 0 | pending (training) | | | | | | | | | | | |
| **TriEncoderCFMNet full (ours)** | 0 | pending (training) | | | | | | | | | | | |
| w/o RGB stream `no_rgb` | 1 | 0.983 | 0.554 | 0.638 | **0.593** | 0.422 | [0.544, 0.640] | 0.474 | 0.871 | 0.754 | 0.861 | 0.050 | 188/200 |
| w/o DEM stream `no_dem` | 1 | 0.985 | 0.594 | 0.633 | **0.613** | 0.442 | [0.568, 0.650] | 0.469 | 0.864 | 0.735 | 0.871 | 0.125 | 136/200 |
| w/o context stream `no_ctx` | 1 | 0.985 | 0.623 | 0.485 | **0.546** | 0.375 | [0.487, 0.600] | 0.361 | 0.718 | 0.769 | 0.814 | 0.425 | 194/200 |
| RGB stream only `rgb_only` | 1 | 0.982 | 0.541 | 0.425 | **0.476** | 0.312 | [0.446, 0.510] | 0.398 | 0.890 | 0.436 | 0.750 | 0.020 | 171/200 |
| context stream only `ctx_only` | 1 | 0.983 | 0.535 | 0.621 | **0.575** | 0.404 | [0.532, 0.613] | 0.488 | 0.922 | 0.492 | 0.776 | 0.050 | 198/200 |
| no topography anywhere `info_no_topo` | 1 | 0.984 | 0.585 | 0.469 | **0.521** | 0.352 | [0.451, 0.579] | 0.366 | 0.763 | 0.758 | 0.791 | 0.075 | 193/200 |
| mean fusion `fusion_mean` | 1 | 0.984 | 0.557 | 0.638 | **0.594** | 0.423 | [0.552, 0.630] | 0.498 | 0.937 | 0.447 | 0.786 | 0.020 | 188/200 |
| concat fusion `fusion_concat` | 1 | 0.983 | 0.544 | 0.659 | **0.596** | 0.424 | [0.554, 0.632] | 0.506 | 0.922 | 0.405 | 0.738 | 0.075 | 105/200 |
| channel-gate fusion `fusion_channelgate` | 1 | 0.986 | 0.641 | 0.592 | **0.616** | 0.445 | [0.568, 0.655] | 0.456 | 0.840 | 0.773 | 0.881 | 0.350 | 161/200 |
| no CFM branch (aux head only) `aux_only` | 1 | 0.986 | 0.625 | 0.638 | **0.631** | 0.461 | [0.585, 0.671] | 0.456 | 0.823 | 0.803 | 0.847 | 0.100 | 166/200 |
| CFM loss off `fm_loss_off` | 1 | 0.984 | 0.570 | 0.675 | **0.618** | 0.447 | [0.570, 0.658] | 0.470 | 0.853 | 0.769 | 0.874 | 0.125 | 81/200 |
| no geomorph loss `no_geo` | 1 | 0.985 | 0.599 | 0.614 | **0.606** | 0.435 | [0.554, 0.651] | 0.422 | 0.778 | 0.792 | 0.855 | 0.150 | 125/200 |
| no velocity smoothness `no_vsmooth` | 0 | pending (queued) | | | | | | | | | | | |
| BCE+Dice loss `bce_dice` | 0 | pending (queued) | | | | | | | | | | | |
| Tversky 0.5/0.5 `tversky_sym` | 0 | pending (queued) | | | | | | | | | | | |
| width 24 `width24` | 0 | pending (queued) | | | | | | | | | | | |
| width 64 `width64` | 0 | pending (queued) | | | | | | | | | | | |
| DEM without slope `no_dem_slope` | 0 | pending (queued) | | | | | | | | | | | |
| ***Pilot regime*** (40 ep, bs 32, FP16) | | | | | | | | | | | | | |
| **TriEncoderCFMNet full (ours)** | 2 | 0.984±0.000 | 0.566±0.005 | 0.648±0.022 | **0.604±0.007** | 0.433±0.007 | [0.559, 0.646] (seed mean) | 0.470±0.018 | 0.879±0.037 | 0.731±0.000 | 0.890±0.005 | 0.125±0.071 | 35/40, 39/40 |
| w/o RGB stream `no_rgb` | 2 | 0.983±0.000 | 0.532±0.004 | 0.683±0.017 | **0.598±0.004** | 0.427±0.004 | [0.551, 0.643] (seed mean) | 0.489±0.003 | 0.902±0.007 | 0.705±0.054 | 0.892±0.018 | 0.138±0.053 | 30/40, 29/39 |
| w/o DEM stream `no_dem` | 2 | 0.983±0.000 | 0.546±0.001 | 0.647±0.034 | **0.592±0.014** | 0.421±0.014 | [0.543, 0.637] (seed mean) | 0.478±0.003 | 0.900±0.012 | 0.729±0.013 | 0.897±0.002 | 0.062±0.018 | 33/40, 34/40 |
| w/o context stream `no_ctx` | 2 | 0.985±0.000 | 0.632±0.008 | 0.471±0.040 | **0.539±0.023** | 0.369±0.022 | [0.482, 0.589] (seed mean) | 0.403±0.033 | 0.814±0.038 | 0.708±0.032 | 0.847±0.014 | 0.087±0.053 | 37/40, 40/40 |
| RGB stream only `rgb_only` | 1 | 0.979 | 0.428 | 0.400 | **0.413** | 0.261 | [0.372, 0.452] | 0.395 | 0.907 | 0.364 | 0.731 | 0.075 | 39/40 |
| context stream only `ctx_only` | 1 | 0.982 | 0.526 | 0.657 | **0.585** | 0.413 | [0.542, 0.621] | 0.488 | 0.899 | 0.470 | 0.786 | 0.125 | 39/40 |
| no topography anywhere `info_no_topo` | 1 | 0.982 | 0.525 | 0.421 | **0.467** | 0.305 | [0.416, 0.513] | 0.409 | 0.879 | 0.576 | 0.823 | 0.050 | 38/40 |
| mean fusion `fusion_mean` | 1 | 0.983 | 0.531 | 0.649 | **0.584** | 0.413 | [0.543, 0.622] | 0.493 | 0.912 | 0.443 | 0.792 | 0.150 | 35/40 |
| concat fusion `fusion_concat` | 1 | 0.984 | 0.556 | 0.642 | **0.596** | 0.424 | [0.556, 0.634] | 0.495 | 0.910 | 0.466 | 0.796 | 0.225 | 32/40 |
| channel-gate fusion `fusion_channelgate` | 1 | 0.983 | 0.542 | 0.663 | **0.597** | 0.425 | [0.550, 0.641] | 0.481 | 0.901 | 0.765 | 0.897 | 0.275 | 35/40 |
| no CFM branch (aux head only) `aux_only` | 1 | 0.984 | 0.558 | 0.664 | **0.607** | 0.436 | [0.560, 0.649] | 0.488 | 0.888 | 0.731 | 0.892 | 0.275 | 40/40 |
| CFM loss off `fm_loss_off` | 1 | 0.984 | 0.561 | 0.624 | **0.591** | 0.419 | [0.535, 0.640] | 0.486 | 0.890 | 0.739 | 0.898 | 0.100 | 40/40 |
| no geomorph loss `no_geo` | 1 | 0.983 | 0.536 | 0.661 | **0.592** | 0.421 | [0.545, 0.636] | 0.475 | 0.899 | 0.746 | 0.890 | 0.100 | 38/40 |
| no velocity smoothness `no_vsmooth` | 1 | 0.984 | 0.580 | 0.630 | **0.604** | 0.432 | [0.554, 0.650] | 0.484 | 0.896 | 0.754 | 0.902 | 0.100 | 40/40 |
| BCE+Dice loss `bce_dice` | 1 | 0.985 | 0.611 | 0.591 | **0.601** | 0.430 | [0.541, 0.654] | 0.481 | 0.868 | 0.731 | 0.905 | 0.350 | 40/40 |
| Tversky 0.5/0.5 `tversky_sym` | 1 | 0.983 | 0.529 | 0.686 | **0.598** | 0.426 | [0.550, 0.640] | 0.486 | 0.910 | 0.727 | 0.887 | 0.800 | 38/40 |
| width 24 `width24` | 1 | 0.983 | 0.534 | 0.655 | **0.588** | 0.417 | [0.542, 0.632] | 0.495 | 0.925 | 0.682 | 0.911 | 0.200 | 32/40 |
| width 64 `width64` | 1 | 0.985 | 0.590 | 0.616 | **0.603** | 0.431 | [0.555, 0.645] | 0.459 | 0.851 | 0.758 | 0.891 | 0.300 | 37/40 |
| DEM without slope `no_dem_slope` | 1 | 0.984 | 0.578 | 0.639 | **0.607** | 0.436 | [0.559, 0.649] | 0.485 | 0.884 | 0.727 | 0.893 | 0.175 | 33/40 |

### 14.6 Sikkim (NE India) zero-shot: trained on Bijie, never trained or tuned on Sikkim


#### 14.6 a. Sikkim, all 714 chips (238 with landslides, 476 without)

Threshold frozen from Bijie validation. Oracle F1 = best F1 if the threshold were tuned on Sikkim itself (an upper bound, not a result).

| Model | Seeds | Accuracy | Precision | Recall | F1 | IoU | F1 95% CI | F1 per landslide image | Image sensitivity | Image specificity | Image AUROC | Threshold | Best epoch / epochs | Oracle F1 (thr tuned on Sikkim) | Transfer = Sikkim F1 / Bijie test F1 |
|:--|--:|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| *Expected (good paper)* | - | *> 0.944 (predict-nothing floor)* | *>= 0.30* | *>= 0.30* | *>= 0.50 x Bijie test F1 (~0.30)* | *>= 0.18* | *lower bound above best baseline's* | *>= 0.30* | *>= 0.80* | *>= 0.70* | *>= 0.80* | *frozen from Bijie val* | *-* | *within 0.03 of frozen-threshold F1* | *>= 0.50* |
| UNet (baseline) | 0 | pending | | | | | | | | | | | | | |
| LinkNet (baseline) | 1 | 0.944 | 0.000 | 0.000 | **0.000** | 0.000 | [0.000, 0.000] | 0.000 | 0.000 | 1.000 | 0.524 | 0.010 | - | 0.000 | - |
| DeepLabV3+ (repo: DeepLabV3-R50) (baseline) | 0 | pending | | | | | | | | | | | | | |
| Transformer-UNet stand-in (baseline) | 0 | pending | | | | | | | | | | | | | |
| Dual-Stream UNet (baseline) | 0 | pending | | | | | | | | | | | | | |
| Dual-Stream Gated (DiGATe) (baseline) | 0 | pending | | | | | | | | | | | | | |
| **TriEncoderCFMNet full (ours)** - paper regime | 0 | pending | | | | | | | | | | | | | |
| w/o RGB stream `no_rgb` - paper regime | 1 | 0.932 | 0.291 | 0.159 | **0.206** | 0.115 | [0.173, 0.240] | 0.172 | 0.798 | 0.523 | 0.714 | 0.010 | - | 0.206 | 0.35 |
| w/o DEM stream `no_dem` - paper regime | 1 | 0.924 | 0.247 | 0.182 | **0.210** | 0.117 | [0.177, 0.241] | 0.185 | 0.790 | 0.414 | 0.674 | 0.125 | - | 0.218 | 0.34 |
| w/o context stream `no_ctx` - paper regime | 1 | 0.924 | 0.258 | 0.201 | **0.226** | 0.127 | [0.192, 0.260] | 0.201 | 0.790 | 0.515 | 0.719 | 0.200 | - | 0.236 | 0.36 |
| RGB stream only `rgb_only` - paper regime | 1 | 0.917 | 0.175 | 0.133 | **0.151** | 0.082 | [0.120, 0.183] | 0.146 | 0.849 | 0.387 | 0.669 | 0.050 | - | 0.161 | 0.33 |
| context stream only `ctx_only` - paper regime | 1 | 0.922 | 0.201 | 0.135 | **0.162** | 0.088 | [0.129, 0.198] | 0.154 | 0.849 | 0.382 | 0.681 | 0.100 | - | 0.174 | 0.34 |
| no topography anywhere `info_no_topo` - paper regime | 1 | 0.919 | 0.221 | 0.184 | **0.201** | 0.112 | [0.169, 0.231] | 0.197 | 0.828 | 0.389 | 0.689 | 0.375 | - | 0.209 | 0.35 |
| mean fusion `fusion_mean` - paper regime | 1 | 0.916 | 0.179 | 0.145 | **0.160** | 0.087 | [0.125, 0.197] | 0.161 | 0.828 | 0.471 | 0.692 | 0.350 | - | 0.182 | 0.33 |
| concat fusion `fusion_concat` - paper regime | 1 | 0.922 | 0.203 | 0.140 | **0.166** | 0.090 | [0.132, 0.199] | 0.158 | 0.845 | 0.355 | 0.659 | 0.125 | - | 0.177 | 0.33 |
| channel-gate fusion `fusion_channelgate` - paper regime | 1 | 0.913 | 0.214 | 0.209 | **0.211** | 0.118 | [0.182, 0.241] | 0.199 | 0.828 | 0.378 | 0.676 | 0.775 | - | 0.222 | 0.36 |
| no CFM branch (aux head only) `aux_only` - paper regime | 1 | 0.931 | 0.285 | 0.165 | **0.209** | 0.117 | [0.176, 0.242] | 0.188 | 0.773 | 0.519 | 0.714 | 0.050 | - | 0.218 | 0.36 |
| CFM loss off `fm_loss_off` - paper regime | 1 | 0.919 | 0.236 | 0.204 | **0.219** | 0.123 | [0.186, 0.249] | 0.207 | 0.853 | 0.418 | 0.711 | 0.050 | - | 0.224 | 0.34 |
| no geomorph loss `no_geo` - paper regime | 1 | 0.925 | 0.241 | 0.163 | **0.195** | 0.108 | [0.167, 0.226] | 0.176 | 0.811 | 0.464 | 0.716 | 0.030 | - | 0.202 | 0.33 |
| no velocity smoothness `no_vsmooth` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | | | |
| BCE+Dice loss `bce_dice` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | | | |
| Tversky 0.5/0.5 `tversky_sym` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | | | |
| width 24 `width24` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | | | |
| width 64 `width64` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | | | |
| DEM without slope `no_dem_slope` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | | | |
| **TriEncoderCFMNet full (ours)** - pilot regime | 3 | 0.930±0.002 | 0.279±0.004 | 0.164±0.017 | **0.206±0.012** | 0.115±0.008 | [0.169, 0.247] (seed mean) | 0.173±0.016 | 0.718±0.051 | 0.562±0.027 | 0.703±0.014 | 0.200±0.156 | - | 0.229±0.011 | 0.40 |
| w/o RGB stream `no_rgb` - pilot regime | 3 | 0.931±0.004 | 0.287±0.025 | 0.161±0.010 | **0.205±0.002** | 0.114±0.001 | [0.167, 0.245] (seed mean) | 0.164±0.008 | 0.709±0.046 | 0.564±0.041 | 0.686±0.020 | 0.093±0.055 | - | 0.226±0.005 | 0.40 |
| w/o DEM stream `no_dem` - pilot regime | 3 | 0.930±0.001 | 0.266±0.013 | 0.151±0.020 | **0.192±0.019** | 0.106±0.012 | [0.157, 0.229] (seed mean) | 0.161±0.014 | 0.688±0.030 | 0.519±0.015 | 0.672±0.015 | 0.300±0.284 | - | 0.218±0.018 | 0.37 |
| w/o context stream `no_ctx` - pilot regime | 3 | 0.931±0.003 | 0.281±0.013 | 0.154±0.020 | **0.198±0.014** | 0.110±0.008 | [0.163, 0.236] (seed mean) | 0.165±0.014 | 0.700±0.049 | 0.602±0.037 | 0.707±0.008 | 0.258±0.088 | - | 0.241±0.006 | 0.39 |
| no topography anywhere `info_no_topo` - pilot regime | 3 | 0.932±0.001 | 0.248±0.004 | 0.113±0.007 | **0.155±0.007** | 0.084±0.004 | [0.120, 0.193] (seed mean) | 0.129±0.005 | 0.587±0.068 | 0.601±0.085 | 0.640±0.023 | 0.165±0.186 | - | 0.178±0.016 | 0.31 |
| mean fusion `fusion_mean` - pilot regime | 3 | 0.927±0.001 | 0.218±0.005 | 0.123±0.010 | **0.157±0.009** | 0.085±0.005 | [0.128, 0.189] (seed mean) | 0.153±0.010 | 0.783±0.046 | 0.483±0.037 | 0.690±0.003 | 0.175±0.075 | - | 0.194±0.009 | 0.37 |
| concat fusion `fusion_concat` - pilot regime | 3 | 0.926±0.001 | 0.226±0.003 | 0.135±0.003 | **0.169±0.003** | 0.092±0.001 | [0.141, 0.199] (seed mean) | 0.159±0.004 | 0.807±0.028 | 0.454±0.032 | 0.690±0.006 | 0.375±0.421 | - | 0.200±0.006 | 0.38 |
| no CFM branch (aux head only) `aux_only` - pilot regime | 3 | 0.929±0.003 | 0.266±0.015 | 0.155±0.018 | **0.195±0.011** | 0.108±0.007 | [0.159, 0.234] (seed mean) | 0.165±0.015 | 0.718±0.058 | 0.526±0.067 | 0.684±0.008 | 0.083±0.038 | - | 0.213±0.011 | 0.37 |
| no geomorph loss `no_geo` - pilot regime | 3 | 0.930±0.003 | 0.278±0.019 | 0.154±0.020 | **0.197±0.016** | 0.109±0.010 | [0.162, 0.236] (seed mean) | 0.166±0.015 | 0.704±0.034 | 0.564±0.040 | 0.698±0.002 | 0.250±0.152 | - | 0.222±0.011 | 0.37 |

#### 14.6 b. Sikkim QC subset (532 chips: the 56 positives whose scar is visible + all 476 negatives)

Removes positives where the 2011 scar is not visible on the 2014 image (pre-registered visibility QC), so label noise does not drive the score.

| Model | Seeds | Accuracy | Precision | Recall | F1 | IoU | F1 95% CI | F1 per landslide image | Image sensitivity | Image specificity | Image AUROC | Threshold | Best epoch / epochs |
|:--|--:|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| *Expected (good paper)* | - | *> 0.983 (predict-nothing floor)* | *>= 0.30* | *>= 0.30* | *>= 0.50 x Bijie test F1 (~0.30)* | *>= 0.18* | *lower bound above best baseline's* | *>= 0.30* | *>= 0.80* | *>= 0.70* | *>= 0.80* | *frozen from Bijie val* | *-* |
| UNet (baseline) | 0 | pending | | | | | | | | | | | |
| LinkNet (baseline) | 1 | 0.983 | 0.000 | 0.000 | **0.000** | 0.000 | [0.000, 0.000] | 0.000 | 0.000 | 1.000 | 0.647 | 0.010 | - |
| DeepLabV3+ (repo: DeepLabV3-R50) (baseline) | 0 | pending | | | | | | | | | | | |
| Transformer-UNet stand-in (baseline) | 0 | pending | | | | | | | | | | | |
| Dual-Stream UNet (baseline) | 0 | pending | | | | | | | | | | | |
| Dual-Stream Gated (DiGATe) (baseline) | 0 | pending | | | | | | | | | | | |
| **TriEncoderCFMNet full (ours)** - paper regime | 0 | pending | | | | | | | | | | | |
| w/o RGB stream `no_rgb` - paper regime | 1 | 0.969 | 0.182 | 0.240 | **0.207** | 0.115 | [0.146, 0.264] | 0.294 | 0.804 | 0.523 | 0.770 | 0.010 | - |
| w/o DEM stream `no_dem` - paper regime | 1 | 0.959 | 0.135 | 0.266 | **0.179** | 0.098 | [0.127, 0.234] | 0.312 | 0.875 | 0.414 | 0.750 | 0.125 | - |
| w/o context stream `no_ctx` - paper regime | 1 | 0.960 | 0.150 | 0.293 | **0.198** | 0.110 | [0.142, 0.260] | 0.335 | 0.821 | 0.515 | 0.770 | 0.200 | - |
| RGB stream only `rgb_only` - paper regime | 1 | 0.953 | 0.081 | 0.174 | **0.111** | 0.058 | [0.069, 0.158] | 0.239 | 0.804 | 0.387 | 0.695 | 0.050 | - |
| context stream only `ctx_only` - paper regime | 1 | 0.958 | 0.090 | 0.168 | **0.117** | 0.062 | [0.074, 0.171] | 0.240 | 0.839 | 0.382 | 0.688 | 0.100 | - |
| no topography anywhere `info_no_topo` - paper regime | 1 | 0.953 | 0.128 | 0.307 | **0.181** | 0.099 | [0.126, 0.240] | 0.346 | 0.911 | 0.389 | 0.767 | 0.375 | - |
| mean fusion `fusion_mean` - paper regime | 1 | 0.951 | 0.081 | 0.187 | **0.113** | 0.060 | [0.067, 0.168] | 0.267 | 0.857 | 0.471 | 0.712 | 0.350 | - |
| concat fusion `fusion_concat` - paper regime | 1 | 0.957 | 0.088 | 0.168 | **0.116** | 0.061 | [0.072, 0.161] | 0.250 | 0.875 | 0.355 | 0.690 | 0.125 | - |
| channel-gate fusion `fusion_channelgate` - paper regime | 1 | 0.948 | 0.123 | 0.343 | **0.181** | 0.100 | [0.127, 0.232] | 0.348 | 0.929 | 0.378 | 0.782 | 0.775 | - |
| no CFM branch (aux head only) `aux_only` - paper regime | 1 | 0.968 | 0.177 | 0.254 | **0.209** | 0.116 | [0.141, 0.272] | 0.328 | 0.857 | 0.519 | 0.778 | 0.050 | - |
| CFM loss off `fm_loss_off` - paper regime | 1 | 0.954 | 0.142 | 0.342 | **0.201** | 0.111 | [0.145, 0.257] | 0.372 | 0.911 | 0.418 | 0.796 | 0.050 | - |
| no geomorph loss `no_geo` - paper regime | 1 | 0.961 | 0.159 | 0.302 | **0.208** | 0.116 | [0.153, 0.261] | 0.325 | 0.929 | 0.464 | 0.812 | 0.030 | - |
| no velocity smoothness `no_vsmooth` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | |
| BCE+Dice loss `bce_dice` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | |
| Tversky 0.5/0.5 `tversky_sym` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | |
| width 24 `width24` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | |
| width 64 `width64` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | |
| DEM without slope `no_dem_slope` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | |
| **TriEncoderCFMNet full (ours)** - pilot regime | 3 | 0.969±0.001 | 0.203±0.008 | 0.296±0.039 | **0.240±0.019** | 0.137±0.012 | [0.164, 0.307] (seed mean) | 0.332±0.040 | 0.827±0.052 | 0.562±0.027 | 0.777±0.025 | 0.200±0.156 | - |
| w/o RGB stream `no_rgb` - pilot regime | 3 | 0.969±0.003 | 0.202±0.007 | 0.293±0.042 | **0.238±0.009** | 0.135±0.006 | [0.165, 0.306] (seed mean) | 0.324±0.030 | 0.833±0.081 | 0.564±0.041 | 0.779±0.038 | 0.093±0.055 | - |
| w/o DEM stream `no_dem` - pilot regime | 3 | 0.966±0.001 | 0.166±0.008 | 0.246±0.005 | **0.198±0.007** | 0.110±0.004 | [0.135, 0.258] (seed mean) | 0.296±0.002 | 0.768±0.018 | 0.519±0.015 | 0.732±0.002 | 0.300±0.284 | - |
| w/o context stream `no_ctx` - pilot regime | 3 | 0.970±0.003 | 0.201±0.018 | 0.263±0.030 | **0.227±0.009** | 0.128±0.006 | [0.155, 0.295] (seed mean) | 0.304±0.025 | 0.780±0.027 | 0.602±0.037 | 0.758±0.008 | 0.258±0.088 | - |
| no topography anywhere `info_no_topo` - pilot regime | 3 | 0.969±0.001 | 0.174±0.011 | 0.215±0.012 | **0.192±0.009** | 0.106±0.006 | [0.127, 0.257] (seed mean) | 0.264±0.008 | 0.714±0.047 | 0.601±0.085 | 0.718±0.018 | 0.165±0.186 | - |
| mean fusion `fusion_mean` - pilot regime | 3 | 0.963±0.001 | 0.120±0.003 | 0.189±0.008 | **0.147±0.003** | 0.079±0.002 | [0.094, 0.202] (seed mean) | 0.271±0.016 | 0.786±0.018 | 0.483±0.037 | 0.715±0.009 | 0.175±0.075 | - |
| concat fusion `fusion_concat` - pilot regime | 3 | 0.962±0.001 | 0.121±0.001 | 0.197±0.010 | **0.150±0.004** | 0.081±0.002 | [0.100, 0.200] (seed mean) | 0.269±0.010 | 0.804±0.036 | 0.454±0.032 | 0.711±0.008 | 0.375±0.421 | - |
| no CFM branch (aux head only) `aux_only` - pilot regime | 3 | 0.967±0.003 | 0.195±0.010 | 0.300±0.031 | **0.235±0.002** | 0.133±0.001 | [0.161, 0.302] (seed mean) | 0.332±0.024 | 0.851±0.063 | 0.526±0.067 | 0.780±0.022 | 0.083±0.038 | - |
| no geomorph loss `no_geo` - pilot regime | 3 | 0.969±0.003 | 0.206±0.021 | 0.290±0.051 | **0.240±0.028** | 0.136±0.018 | [0.163, 0.307] (seed mean) | 0.328±0.044 | 0.857±0.047 | 0.564±0.040 | 0.782±0.026 | 0.250±0.152 | - |

#### 14.6 c. Sikkim QC positives only (56 chips, scar visible)

How well outlines are drawn when the landslide is visible; specificity and AUROC are undefined (no negatives).

| Model | Seeds | Accuracy | Precision | Recall | F1 | IoU | F1 95% CI | F1 per landslide image | Image sensitivity | Image specificity | Image AUROC | Threshold | Best epoch / epochs |
|:--|--:|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| *Expected (good paper)* | - | *-* | *>= 0.50* | *>= 0.40* | *>= 0.45* | *>= 0.29* | *-* | *>= 0.40* | *>= 0.85* | *n/a (no negatives)* | *n/a* | *frozen* | *-* |
| UNet (baseline) | 0 | pending | | | | | | | | | | | |
| LinkNet (baseline) | 1 | 0.840 | 0.000 | 0.000 | **0.000** | 0.000 | [0.000, 0.000] | 0.000 | 0.000 | 0.000 | - | 0.010 | - |
| DeepLabV3+ (repo: DeepLabV3-R50) (baseline) | 0 | pending | | | | | | | | | | | |
| Transformer-UNet stand-in (baseline) | 0 | pending | | | | | | | | | | | |
| Dual-Stream UNet (baseline) | 0 | pending | | | | | | | | | | | |
| Dual-Stream Gated (DiGATe) (baseline) | 0 | pending | | | | | | | | | | | |
| **TriEncoderCFMNet full (ours)** - paper regime | 0 | pending | | | | | | | | | | | |
| w/o RGB stream `no_rgb` - paper regime | 1 | 0.848 | 0.559 | 0.240 | **0.336** | 0.202 | [0.246, 0.426] | 0.294 | 0.804 | 0.000 | - | 0.010 | - |
| w/o DEM stream `no_dem` - paper regime | 1 | 0.852 | 0.581 | 0.266 | **0.365** | 0.223 | [0.274, 0.441] | 0.312 | 0.875 | 0.000 | - | 0.125 | - |
| w/o context stream `no_ctx` - paper regime | 1 | 0.838 | 0.490 | 0.293 | **0.367** | 0.225 | [0.272, 0.451] | 0.335 | 0.821 | 0.000 | - | 0.200 | - |
| RGB stream only `rgb_only` - paper regime | 1 | 0.846 | 0.559 | 0.174 | **0.265** | 0.153 | [0.174, 0.352] | 0.239 | 0.804 | 0.000 | - | 0.050 | - |
| context stream only `ctx_only` - paper regime | 1 | 0.849 | 0.603 | 0.168 | **0.262** | 0.151 | [0.171, 0.349] | 0.240 | 0.839 | 0.000 | - | 0.100 | - |
| no topography anywhere `info_no_topo` - paper regime | 1 | 0.855 | 0.587 | 0.307 | **0.403** | 0.252 | [0.307, 0.483] | 0.346 | 0.911 | 0.000 | - | 0.375 | - |
| mean fusion `fusion_mean` - paper regime | 1 | 0.851 | 0.618 | 0.187 | **0.287** | 0.167 | [0.187, 0.392] | 0.267 | 0.857 | 0.000 | - | 0.350 | - |
| concat fusion `fusion_concat` - paper regime | 1 | 0.846 | 0.568 | 0.168 | **0.259** | 0.149 | [0.172, 0.347] | 0.250 | 0.875 | 0.000 | - | 0.125 | - |
| channel-gate fusion `fusion_channelgate` - paper regime | 1 | 0.840 | 0.500 | 0.343 | **0.407** | 0.255 | [0.331, 0.477] | 0.348 | 0.929 | 0.000 | - | 0.775 | - |
| no CFM branch (aux head only) `aux_only` - paper regime | 1 | 0.850 | 0.574 | 0.254 | **0.352** | 0.213 | [0.251, 0.451] | 0.328 | 0.857 | 0.000 | - | 0.050 | - |
| CFM loss off `fm_loss_off` - paper regime | 1 | 0.847 | 0.535 | 0.342 | **0.417** | 0.264 | [0.321, 0.489] | 0.372 | 0.911 | 0.000 | - | 0.050 | - |
| no geomorph loss `no_geo` - paper regime | 1 | 0.847 | 0.538 | 0.302 | **0.387** | 0.240 | [0.301, 0.456] | 0.325 | 0.929 | 0.000 | - | 0.030 | - |
| no velocity smoothness `no_vsmooth` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | |
| BCE+Dice loss `bce_dice` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | |
| Tversky 0.5/0.5 `tversky_sym` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | |
| width 24 `width24` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | |
| width 64 `width64` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | |
| DEM without slope `no_dem_slope` - paper regime | 0 | pending (Bijie run queued) | | | | | | | | | | | |
| **TriEncoderCFMNet full (ours)** - pilot regime | 3 | 0.855±0.001 | 0.595±0.017 | 0.296±0.039 | **0.393±0.032** | 0.245±0.025 | [0.295, 0.482] (seed mean) | 0.332±0.040 | 0.827±0.052 | 0.000±0.000 | - | 0.200±0.156 | - |
| w/o RGB stream `no_rgb` - pilot regime | 3 | 0.857±0.003 | 0.613±0.041 | 0.293±0.042 | **0.394±0.028** | 0.246±0.022 | [0.295, 0.480] (seed mean) | 0.324±0.030 | 0.833±0.081 | 0.000±0.000 | - | 0.093±0.055 | - |
| w/o DEM stream `no_dem` - pilot regime | 3 | 0.850±0.005 | 0.573±0.039 | 0.246±0.005 | **0.344±0.012** | 0.208±0.009 | [0.250, 0.429] (seed mean) | 0.296±0.002 | 0.768±0.018 | 0.000±0.000 | - | 0.300±0.284 | - |
| w/o context stream `no_ctx` - pilot regime | 3 | 0.850±0.001 | 0.567±0.019 | 0.263±0.030 | **0.359±0.026** | 0.219±0.019 | [0.258, 0.446] (seed mean) | 0.304±0.025 | 0.780±0.027 | 0.000±0.000 | - | 0.258±0.088 | - |
| no topography anywhere `info_no_topo` - pilot regime | 3 | 0.850±0.005 | 0.590±0.048 | 0.215±0.012 | **0.315±0.019** | 0.187±0.013 | [0.218, 0.404] (seed mean) | 0.264±0.008 | 0.714±0.047 | 0.000±0.000 | - | 0.165±0.186 | - |
| mean fusion `fusion_mean` - pilot regime | 3 | 0.852±0.001 | 0.628±0.018 | 0.189±0.008 | **0.290±0.009** | 0.170±0.006 | [0.194, 0.387] (seed mean) | 0.271±0.016 | 0.786±0.018 | 0.000±0.000 | - | 0.175±0.075 | - |
| concat fusion `fusion_concat` - pilot regime | 3 | 0.848±0.001 | 0.577±0.005 | 0.197±0.010 | **0.294±0.012** | 0.172±0.008 | [0.208, 0.379] (seed mean) | 0.269±0.010 | 0.804±0.036 | 0.000±0.000 | - | 0.375±0.421 | - |
| no CFM branch (aux head only) `aux_only` - pilot regime | 3 | 0.855±0.001 | 0.591±0.019 | 0.300±0.031 | **0.397±0.023** | 0.248±0.018 | [0.300, 0.483] (seed mean) | 0.332±0.024 | 0.851±0.063 | 0.000±0.000 | - | 0.083±0.038 | - |
| no geomorph loss `no_geo` - pilot regime | 3 | 0.857±0.004 | 0.612±0.038 | 0.290±0.051 | **0.391±0.046** | 0.243±0.035 | [0.291, 0.479] (seed mean) | 0.328±0.044 | 0.857±0.047 | 0.000±0.000 | - | 0.250±0.152 | - |

#### 14.6 d. Sikkim with the DEM zeroed at test time (all 714 chips)

Tests whether transfer depends on the DEM source (Copernicus 30 m on Sikkim vs per-tile DEM on Bijie). A model that genuinely uses topography should drop; a model that is robust to the DEM swap should drop less than it gains in-domain.

| Model | Seeds | F1 DEM on | F1 DEM off | Precision DEM off | Recall DEM off | IoU DEM off | AUROC DEM off | Drop in F1 |
|:--|--:|:--|:--|:--|:--|:--|:--|:--|
| *Expected (good paper)* | - | *see 14.6 a* | *> 0* | - | - | - | - | *> 0 for models that use the DEM; reported, not hidden* |
| w/o RGB stream `no_rgb` - paper regime | 1 | 0.206 | **0.059** | 0.254 | 0.033 | 0.030 | 0.580 | +0.147 |
| w/o DEM stream `no_dem` - paper regime | 1 | 0.210 | **0.132** | 0.233 | 0.092 | 0.070 | 0.635 | +0.078 |
| w/o context stream `no_ctx` - paper regime | 1 | 0.226 | **0.000** | 0.000 | 0.000 | 0.000 | 0.545 | +0.226 |
| RGB stream only `rgb_only` - paper regime | 1 | 0.151 | **0.151** | 0.175 | 0.133 | 0.082 | 0.669 | +0.000 |
| context stream only `ctx_only` - paper regime | 1 | 0.162 | **0.096** | 0.219 | 0.061 | 0.050 | 0.645 | +0.066 |
| no topography anywhere `info_no_topo` - paper regime | 1 | 0.201 | **0.201** | 0.221 | 0.184 | 0.112 | 0.689 | +0.000 |
| mean fusion `fusion_mean` - paper regime | 1 | 0.160 | **0.006** | 0.293 | 0.003 | 0.003 | 0.590 | +0.154 |
| concat fusion `fusion_concat` - paper regime | 1 | 0.166 | **0.010** | 0.357 | 0.005 | 0.005 | 0.581 | +0.156 |
| channel-gate fusion `fusion_channelgate` - paper regime | 1 | 0.211 | **0.114** | 0.211 | 0.078 | 0.061 | 0.702 | +0.097 |
| no CFM branch (aux head only) `aux_only` - paper regime | 1 | 0.209 | **0.071** | 0.358 | 0.039 | 0.037 | 0.610 | +0.138 |
| CFM loss off `fm_loss_off` - paper regime | 1 | 0.219 | **0.085** | 0.131 | 0.063 | 0.044 | 0.583 | +0.134 |
| no geomorph loss `no_geo` - paper regime | 1 | 0.195 | **0.032** | 0.372 | 0.017 | 0.016 | 0.614 | +0.163 |
| **TriEncoderCFMNet full (ours)** - pilot regime | 3 | 0.206±0.012 | **0.072±0.062** | 0.364±0.083 | 0.043±0.039 | 0.038±0.033 | 0.584±0.132 | +0.134 |
| w/o RGB stream `no_rgb` - pilot regime | 3 | 0.205±0.002 | **0.049±0.042** | 0.295±0.066 | 0.027±0.024 | 0.025±0.022 | 0.560±0.078 | +0.157 |
| w/o DEM stream `no_dem` - pilot regime | 3 | 0.192±0.019 | **0.154±0.046** | 0.304±0.029 | 0.108±0.042 | 0.084±0.027 | 0.680±0.007 | +0.038 |
| w/o context stream `no_ctx` - pilot regime | 3 | 0.198±0.014 | **0.086±0.052** | 0.354±0.109 | 0.053±0.039 | 0.046±0.029 | 0.676±0.015 | +0.112 |
| no topography anywhere `info_no_topo` - pilot regime | 3 | 0.155±0.007 | **0.155±0.007** | 0.248±0.004 | 0.113±0.007 | 0.084±0.004 | 0.640±0.023 | +0.000 |
| mean fusion `fusion_mean` - pilot regime | 3 | 0.157±0.009 | **0.056±0.018** | 0.259±0.018 | 0.032±0.011 | 0.029±0.009 | 0.655±0.009 | +0.101 |
| concat fusion `fusion_concat` - pilot regime | 3 | 0.169±0.003 | **0.037±0.002** | 0.268±0.018 | 0.020±0.001 | 0.019±0.001 | 0.655±0.016 | +0.132 |
| no CFM branch (aux head only) `aux_only` - pilot regime | 3 | 0.195±0.011 | **0.058±0.038** | 0.331±0.034 | 0.033±0.023 | 0.030±0.020 | 0.618±0.052 | +0.137 |
| no geomorph loss `no_geo` - pilot regime | 3 | 0.197±0.016 | **0.090±0.068** | 0.316±0.071 | 0.059±0.049 | 0.048±0.037 | 0.629±0.087 | +0.108 |

### 14.7 Inference modes of the full model (Bijie test, L4S official test)

`aux` = auxiliary UNet head (used everywhere above, the honest read-out); `released` = the released K=6 flow read-out (what the manuscript's code returns); `inverse` = flow read-out with the inverse decoder. A good paper should report the mode it uses and show the flow read-out is not worse than `aux`.

| Model / mode | Seeds | Accuracy | Precision | Recall | F1 | IoU | F1 95% CI | F1 per landslide image | Image sensitivity | Image specificity | Image AUROC | Threshold | Best epoch / epochs |
|:--|--:|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| full, paper regime, Bijie test, `aux` | 0 | pending | | | | | | | | | | | |
| full, paper regime, Bijie test, `released` | 0 | pending | | | | | | | | | | | |
| full, paper regime, Bijie test, `inverse` | 0 | pending | | | | | | | | | | | |
| full, paper regime, L4S official test, `aux` | 0 | pending | | | | | | | | | | | |
| full, paper regime, L4S official test, `released` | 0 | pending | | | | | | | | | | | |
| full, paper regime, L4S official test, `inverse` | 0 | pending | | | | | | | | | | | |
| full, pilot regime, Bijie test, `aux` | 3 | 0.972±0.001 | 0.499±0.010 | 0.535±0.007 | **0.516±0.008** | 0.348±0.008 | [0.439, 0.583] (seed mean) | 0.505±0.009 | 0.909±0.039 | 0.723±0.006 | 0.908±0.011 | 0.200±0.156 | 32/40, 40/40, 40/40 |
| full, pilot regime, Bijie test, `released` | 3 | 0.925±0.082 | 0.387±0.231 | 0.514±0.282 | **0.350±0.117** | 0.216±0.083 | [0.285, 0.418] (seed mean) | 0.412±0.024 | 0.899±0.101 | 0.409±0.365 | 0.851±0.045 | 0.323±0.543 | 32/40, 40/40, 40/40 |
| full, pilot regime, Bijie test, `inverse` | 3 | 0.972±0.002 | 0.493±0.029 | 0.510±0.006 | **0.501±0.012** | 0.335±0.011 | [0.424, 0.569] (seed mean) | 0.496±0.005 | 0.894±0.023 | 0.608±0.116 | 0.890±0.016 | 0.017±0.012 | 32/40, 40/40, 40/40 |
| full, pilot regime, L4S official test, `aux` | 2 | 0.984±0.000 | 0.566±0.005 | 0.648±0.022 | **0.604±0.007** | 0.433±0.007 | [0.559, 0.646] (seed mean) | 0.470±0.018 | 0.879±0.037 | 0.731±0.000 | 0.890±0.005 | 0.125±0.071 | 35/40, 39/40 |
| full, pilot regime, L4S official test, `released` | 2 | 0.502±0.682 | 0.294±0.390 | 0.815±0.259 | **0.318±0.398** | 0.223±0.289 | [0.292, 0.344] (seed mean) | 0.253±0.288 | 0.924±0.108 | 0.368±0.520 | 0.870±0.027 | 0.015±0.007 | 35/40, 39/40 |
| full, pilot regime, L4S official test, `inverse` | 2 | 0.984±0.000 | 0.582±0.018 | 0.633±0.038 | **0.606±0.007** | 0.434±0.008 | [0.559, 0.650] (seed mean) | 0.464±0.024 | 0.865±0.055 | 0.765±0.031 | 0.896±0.008 | 0.010±0.000 | 35/40, 39/40 |
<!-- END AUTO:metrics -->
