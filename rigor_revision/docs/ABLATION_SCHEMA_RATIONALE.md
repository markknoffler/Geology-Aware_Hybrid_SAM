# The ablation schema: what each split is for and what a convincing paper needs it to show

> **How to cite this document:** `rigor_revision/docs/ABLATION_SCHEMA_RATIONALE.md`.
> Part I (sections 0-7) explains *what* each ablation is, *why* it is in the schema, and *what result a convincing paper needs* (design intent).
> Part II (sections M, 8-14) explains *what was run*, with which settings and seeds, *what was expected versus what was observed*, the full result tables, the Sikkim test set, and the retrained baselines.
> Part III (sections 15-17) gives the architecture and configuration of every model and run, the paper's result tables as empty templates, and what every metric in every row must show.
> Part IV (section 18) gives **one complete set of empty ablation tables per dataset and per training regime** (Bijie paper / pilot, Landslide4Sense paper / pilot), baseline tables per dataset and regime, the dataset-specific expectations for every row, and the gaps in the run plan that this analysis found.
> Part V (section 19) explains why each benchmark model and each evaluation split exists, gives the comparative tables of the retrained baselines on Bijie, Landslide4Sense and Sikkim (our model's row left empty on purpose), explains why only Bijie-trained models are tested on Sikkim, and records the experimental details of our ablation campaign and of our model's Sikkim test.
> The dated decisions are in `research_logs.md` (entries P3-ablation/*, P4-crossregion/*); tables are regenerated from the result files by the scripts named in each section.
>
> Contents: 0 Principles · 1 Stream ablations · 2 Fusion ablations · 3 Flow-matching ablations · 4 Loss ablations · 5 Capacity · 6 Non-training experiments · 7 What the schema must say ·
> 8 Run status · 9 Configurations, seeds, hyperparameters (9.5: is the paper regime exactly the manuscript?) · 10 Expected vs observed · 11 Full ablation tables · 12 Sikkim in depth · 13 Retrained baselines: verification, in-domain and Sikkim tables · **M Metrics (definitions; read first)** · **14 Every run, every metric (all tables, with the values a good paper needs)** ·
> **15 Architecture and configuration of every model and run (ours, each ablation, each baseline, Sikkim zero-shot)** · **16 Paper result tables (empty templates)** · **17 What every metric in every row must show** ·
> **18 Per-dataset, per-regime ablation sets (B-P, B-R, L-P, L-R; baselines BL-*; optional Bijie → L4S)** ·
> **19 Why each benchmark and split exists; baseline comparison on Bijie, L4S and Sikkim; experimental details of the ablations and of the Sikkim test**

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
| UNet | 2 | 0.873 | 0.882±0.006 | +0.009 | 0.842 | 0.853±0.006 | 0.913±0.023 / 0.931±0.016 | 125±34 | reproduced (|diff| <= 0.03) |
| LinkNet | 1 | - | 0.733 | +nan | - | 0.733 | 1.000 / 0.733 | 1 | - |
| DeepLabV3+ (repo: DeepLabV3-R50) | 2 | 0.927 | 0.942±0.002 | +0.015 | 0.899 | 0.918±0.003 | 0.951±0.008 / 0.963±0.005 | 125±25 | reproduced (|diff| <= 0.03) |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 1 | 0.830-0.855 (6 rows) | 0.839 | -0.002 | 0.798-0.825 | 0.808 | 0.874 / 0.921 | 142 | reproduced (|diff| <= 0.03) |
| Dual-Stream UNet | 1 | 0.875 | 0.895 | +0.020 | 0.843 | 0.866 | 0.930 / 0.925 | 98 | reproduced (|diff| <= 0.03) |
| Dual-Stream Gated (DiGATe) | 1 | 0.897 | 0.893 | -0.004 | 0.869 | 0.865 | 0.924 / 0.932 | 68 | reproduced (|diff| <= 0.03) |
| **TriEncoderCFMNet full, retrained (paper regime; metric at thr 0.6 as train.py)** | 3 | 0.817 (Table 2 prints 0.739 for L4S) | 0.771±0.047 | -0.046 | 0.789 | 0.740±0.049 | 0.812±0.065 / 0.893±0.018 | 122±20 | close (<= 0.06) |

### 13.1 Verification on Landslide4Sense: manuscript metric (best-epoch validation, per-image mean, threshold 0.5)

| Baseline | seeds | manuscript val F1 | retrained val F1 | diff | manuscript val IoU | retrained val IoU | retrained P / R | best epoch | verdict |
|:--|--:|:--|:--|--:|:--|:--|:--|:--|:--|
| UNet | 1 | 0.680 | 0.657 | -0.023 | 0.611 | 0.581 | 0.687 / 0.802 | 171 | reproduced (|diff| <= 0.03) |
| LinkNet | 1 | 0.431 | 0.481 | +0.050 | 0.359 | 0.406 | 0.537 / 0.718 | 141 | close (<= 0.06) |
| DeepLabV3+ (repo: DeepLabV3-R50) | 1 | 0.710 | 0.691 | -0.019 | 0.636 | 0.614 | 0.744 / 0.776 | 91 | reproduced (|diff| <= 0.03) |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 1 | 0.603-0.632 (6 rows) | 0.592 | -0.027 | 0.535-0.560 | 0.521 | 0.682 / 0.743 | 97 | reproduced (|diff| <= 0.03) |
| Dual-Stream UNet | 1 | 0.656 | 0.656 | -0.000 | 0.581 | 0.577 | 0.675 / 0.810 | 77 | reproduced (|diff| <= 0.03) |
| Dual-Stream Gated (DiGATe) | 1 | 0.710 | 0.681 | -0.029 | 0.634 | 0.602 | 0.719 / 0.801 | 99 | reproduced (|diff| <= 0.03) |
| **TriEncoderCFMNet full, retrained (paper regime; metric at thr 0.6 as train.py)** | 1 | 0.705 (Table 2 prints 0.739 for L4S) | 0.667 | -0.038 | 0.632 | 0.591 | 0.735 / 0.759 | 57 | close (<= 0.06) |

### 13.2 Bijie held-out test: pooled metrics, threshold frozen from val

| Model | seeds | Accuracy | Precision | Recall | F1 | IoU |
|:--|--:|:--|:--|:--|:--|:--|
| UNet | 2 | 0.985±0.001 | 0.741±0.003 | 0.736±0.032 | **0.738±0.017** | 0.585±0.022 |
| LinkNet | 1 | 0.972 | 0.000 | 0.000 | **0.000** | 0.000 |
| DeepLabV3+ (repo: DeepLabV3-R50) | 2 | 0.991±0.001 | 0.843±0.029 | 0.852±0.019 | **0.847±0.024** | 0.735±0.037 |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 1 | 0.980 | 0.626 | 0.684 | **0.654** | 0.485 |
| Dual-Stream UNet | 1 | 0.988 | 0.782 | 0.773 | **0.777** | 0.636 |
| Dual-Stream Gated (DiGATe) | 1 | 0.986 | 0.731 | 0.773 | **0.751** | 0.602 |
| **TriEncoderCFMNet full (pilot regime)** | 3 | 0.972±0.001 | 0.499±0.010 | 0.535±0.007 | **0.516±0.008** | 0.348±0.008 |
| **TriEncoderCFMNet full (paper regime, retrained)** | 3 | 0.979±0.000 | 0.633±0.015 | 0.605±0.024 | **0.618±0.008** | 0.448±0.009 |
| TriEncoderCFMNet `no_ctx` (paper regime) | 1 | 0.980 | 0.641 | 0.617 | **0.629** | 0.459 |
| TriEncoderCFMNet `fm_loss_off` (paper regime) | 1 | 0.980 | 0.656 | 0.616 | **0.636** | 0.466 |
| TriEncoderCFMNet `aux_only` (paper regime) | 1 | 0.977 | 0.590 | 0.580 | **0.585** | 0.414 |
| TriEncoderCFMNet `no_geo` (paper regime) | 1 | 0.978 | 0.622 | 0.575 | **0.598** | 0.426 |

### 13.2 Landslide4Sense held-out test: pooled metrics, threshold frozen from val

| Model | seeds | Accuracy | Precision | Recall | F1 | IoU |
|:--|--:|:--|:--|:--|:--|:--|
| UNet | 1 | 0.983 | 0.634 | 0.792 | **0.704** | 0.543 |
| LinkNet | 1 | 0.973 | 0.488 | 0.657 | **0.560** | 0.389 |
| DeepLabV3+ (repo: DeepLabV3-R50) | 1 | 0.983 | 0.652 | 0.745 | **0.696** | 0.533 |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 1 | 0.977 | 0.549 | 0.753 | **0.635** | 0.465 |
| Dual-Stream UNet | 1 | 0.984 | 0.666 | 0.776 | **0.717** | 0.559 |
| Dual-Stream Gated (DiGATe) | 1 | 0.984 | 0.679 | 0.762 | **0.718** | 0.560 |
| **TriEncoderCFMNet full (pilot regime)** | 2 | 0.984±0.000 | 0.679±0.004 | 0.729±0.001 | **0.703±0.002** | 0.542±0.002 |
| **TriEncoderCFMNet full (paper regime, retrained)** | 1 | 0.984 | 0.671 | 0.736 | **0.702** | 0.541 |
| TriEncoderCFMNet `no_ctx` (paper regime) | 1 | 0.984 | 0.687 | 0.707 | **0.697** | 0.535 |
| TriEncoderCFMNet `fm_loss_off` (paper regime) | 1 | 0.984 | 0.668 | 0.734 | **0.699** | 0.538 |
| TriEncoderCFMNet `aux_only` (paper regime) | 1 | 0.984 | 0.670 | 0.748 | **0.707** | 0.546 |
| TriEncoderCFMNet `no_geo` (paper regime) | 1 | 0.984 | 0.681 | 0.735 | **0.707** | 0.547 |

### 13.2 Landslide4Sense official 800-patch test: pooled metrics, threshold frozen from val

| Model | seeds | Accuracy | Precision | Recall | F1 | IoU |
|:--|--:|:--|:--|:--|:--|:--|
| UNet | 1 | 0.980 | 0.468 | 0.571 | **0.514** | 0.346 |
| LinkNet | 1 | 0.979 | 0.444 | 0.468 | **0.455** | 0.295 |
| DeepLabV3+ (repo: DeepLabV3-R50) | 1 | 0.983 | 0.543 | 0.481 | **0.510** | 0.342 |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 1 | 0.983 | 0.578 | 0.373 | **0.454** | 0.293 |
| Dual-Stream UNet | 1 | 0.984 | 0.582 | 0.614 | **0.598** | 0.426 |
| Dual-Stream Gated (DiGATe) | 1 | 0.985 | 0.613 | 0.608 | **0.611** | 0.439 |
| **TriEncoderCFMNet full (pilot regime)** | 2 | 0.984±0.000 | 0.566±0.005 | 0.648±0.022 | **0.604±0.007** | 0.433±0.007 |
| **TriEncoderCFMNet full (paper regime, retrained)** | 1 | 0.985 | 0.596 | 0.658 | **0.625** | 0.455 |
| TriEncoderCFMNet `no_ctx` (paper regime) | 1 | 0.985 | 0.623 | 0.485 | **0.546** | 0.375 |
| TriEncoderCFMNet `fm_loss_off` (paper regime) | 1 | 0.984 | 0.570 | 0.675 | **0.618** | 0.447 |
| TriEncoderCFMNet `aux_only` (paper regime) | 1 | 0.986 | 0.625 | 0.638 | **0.631** | 0.461 |
| TriEncoderCFMNet `no_geo` (paper regime) | 1 | 0.985 | 0.599 | 0.614 | **0.606** | 0.435 |

### 13.3 Sikkim (NE India) zero-shot, all 714 chips: trained on Bijie, threshold frozen from Bijie val, pooled metrics

| Model | seeds | Accuracy | Precision | Recall | F1 | IoU | F1 QC subset | F1 QC positives | image AUROC |
|:--|--:|:--|:--|:--|:--|:--|:--|:--|:--|
| UNet | 2 | 0.918±0.003 | 0.215±0.005 | 0.176±0.010 | **0.194±0.004** | 0.107±0.002 | 0.141±0.021 | 0.324±0.035 | 0.635±0.011 |
| LinkNet | 1 | 0.944 | 0.000 | 0.000 | **0.000** | 0.000 | 0.000 | 0.000 | 0.524 |
| DeepLabV3+ (repo: DeepLabV3-R50) | 2 | 0.930±0.002 | 0.250±0.001 | 0.124±0.012 | **0.166±0.011** | 0.090±0.006 | 0.126±0.009 | 0.246±0.007 | 0.655±0.015 |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 1 | 0.933 | 0.312 | 0.163 | **0.214** | 0.120 | 0.164 | 0.283 | 0.637 |
| Dual-Stream UNet | 1 | 0.882 | 0.146 | 0.233 | **0.180** | 0.099 | 0.094 | 0.355 | 0.583 |
| Dual-Stream Gated (DiGATe) | 1 | 0.926 | 0.273 | 0.200 | **0.231** | 0.131 | 0.192 | 0.374 | 0.663 |
| **TriEncoderCFMNet full (pilot regime)** | 3 | 0.930±0.002 | 0.279±0.004 | 0.164±0.017 | **0.206±0.012** | 0.115±0.008 | 0.240±0.019 | 0.393±0.032 | 0.703±0.014 |
| **TriEncoderCFMNet full (paper regime, retrained)** | 3 | 0.925±0.006 | 0.252±0.020 | 0.177±0.021 | **0.207±0.007** | 0.115±0.004 | 0.201±0.013 | 0.372±0.028 | 0.714±0.014 |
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
| UNet | 79 | 0.987 | 0.891 | 0.933 | 0.873 | 0.842 | 2 | 101, 149 | 0.987±0.001 | 0.913±0.023 | 0.931±0.016 | **0.882±0.006** | 0.853±0.006 | +0.009 | reproduced |
| DeepLabV3+ | 92 | 0.989 | 0.929 | 0.966 | 0.927 | 0.899 | 2 | 143, 107 | 0.992±0.001 | 0.951±0.008 | 0.963±0.005 | **0.942±0.002** | 0.918±0.003 | +0.015 | reproduced |
| TransUNet (retrained = stand-in) | 89 | 0.983 | 0.889 | 0.908 | 0.845 | 0.815 | 1 | 142 | 0.984 | 0.874 | 0.921 | **0.839** | 0.808 | -0.006 | reproduced |
| ShapeFormer (retrained = stand-in) | 86 | 0.984 | 0.892 | 0.899 | 0.840 | 0.810 | 1 | 142 | 0.984 | 0.874 | 0.921 | **0.839** | 0.808 | -0.001 | reproduced |
| RMAU-Net (retrained = stand-in) | 77 | 0.981 | 0.859 | 0.924 | 0.830 | 0.798 | 1 | 142 | 0.984 | 0.874 | 0.921 | **0.839** | 0.808 | +0.009 | reproduced |
| DEP-UNet (retrained = stand-in) | 96 | 0.982 | 0.850 | 0.934 | 0.831 | 0.799 | 1 | 142 | 0.984 | 0.874 | 0.921 | **0.839** | 0.808 | +0.008 | reproduced |
| EMR-HRNet (retrained = stand-in) | 89 | 0.983 | 0.903 | 0.905 | 0.846 | 0.818 | 1 | 142 | 0.984 | 0.874 | 0.921 | **0.839** | 0.808 | -0.007 | reproduced |
| GMNet (retrained = stand-in) | 75 | 0.983 | 0.900 | 0.909 | 0.855 | 0.825 | 1 | 142 | 0.984 | 0.874 | 0.921 | **0.839** | 0.808 | -0.016 | reproduced |
| Dual-Stream UNet | 58 | 0.986 | 0.902 | 0.928 | 0.875 | 0.843 | 1 | 98 | 0.987 | 0.930 | 0.925 | **0.895** | 0.866 | +0.020 | reproduced |
| Dual-Stream Gated | 99 | 0.988 | 0.928 | 0.929 | 0.897 | 0.869 | 1 | 68 | 0.985 | 0.924 | 0.932 | **0.893** | 0.865 | -0.004 | reproduced |
| TriEncoderCFMNet | 112 | 0.981 | 0.885 | 0.864 | 0.817 | 0.789 | 3 | 145, 110, 111 | 0.980±0.001 | 0.812±0.065 | 0.893±0.018 | **0.771±0.047** | 0.740±0.049 | -0.046 | close |
| LinkNet | not in manuscript table | - | - | - | - | - | 1 | 1 | 0.974 | 1.000 | 0.733 | **0.733** | 0.733 | - | nothing to verify against |

#### 14.2 b. Verification on Landslide4Sense: manuscript metric, best-epoch validation

Same metric as the manuscript tables (per-image ratios with eps 1e-6, averaged per batch; threshold 0.5 for baselines as in the baseline scripts, 0.6 for TriEncoderCFMNet as in `train.py`). Verdict: |dF1| <= 0.03 reproduced, <= 0.06 close, otherwise not reproduced.

| Manuscript row | Manuscript: best ep | Accuracy | Precision | Recall | F1 | IoU | Retrained: seeds | best ep | Accuracy | Precision | Recall | F1 | IoU | dF1 | Verdict |
|:--|--:|:--|:--|:--|:--|:--|--:|:--|:--|:--|:--|:--|:--|--:|:--|
| *Expected (good paper)* | - | - | - | - | - | - | - | - | *within 0.03 of manuscript* | *within 0.03* | *within 0.03* | *within 0.03* | *within 0.03* | *<= 0.03* | *reproduced* |
| UNet | 93 | 0.984 | 0.795 | 0.719 | 0.680 | 0.611 | 1 | 171 | 0.986 | 0.687 | 0.802 | **0.657** | 0.581 | -0.023 | reproduced |
| LinkNet | 99 | 0.973 | 0.487 | 0.735 | 0.431 | 0.359 | 1 | 141 | 0.979 | 0.537 | 0.718 | **0.481** | 0.406 | +0.050 | close |
| DeepLabV3+ | 85 | 0.984 | 0.789 | 0.749 | 0.710 | 0.636 | 1 | 91 | 0.985 | 0.744 | 0.776 | **0.691** | 0.614 | -0.019 | reproduced |
| TransUNet (retrained = stand-in) | 92 | 0.976 | 0.714 | 0.750 | 0.619 | 0.551 | 1 | 97 | 0.981 | 0.682 | 0.743 | **0.592** | 0.521 | -0.027 | reproduced |
| ShapeFormer (retrained = stand-in) | 95 | 0.975 | 0.675 | 0.802 | 0.632 | 0.560 | 1 | 97 | 0.981 | 0.682 | 0.743 | **0.592** | 0.521 | -0.040 | close |
| RMAU-Net (retrained = stand-in) | 83 | 0.977 | 0.691 | 0.756 | 0.618 | 0.548 | 1 | 97 | 0.981 | 0.682 | 0.743 | **0.592** | 0.521 | -0.026 | reproduced |
| DEP-UNet (retrained = stand-in) | 82 | 0.977 | 0.669 | 0.770 | 0.603 | 0.535 | 1 | 97 | 0.981 | 0.682 | 0.743 | **0.592** | 0.521 | -0.011 | reproduced |
| EMR-HRNet (retrained = stand-in) | 94 | 0.975 | 0.674 | 0.784 | 0.627 | 0.557 | 1 | 97 | 0.981 | 0.682 | 0.743 | **0.592** | 0.521 | -0.035 | close |
| GMNet (retrained = stand-in) | 79 | 0.978 | 0.669 | 0.779 | 0.616 | 0.545 | 1 | 97 | 0.981 | 0.682 | 0.743 | **0.592** | 0.521 | -0.024 | reproduced |
| Dual-Stream UNet | 95 | 0.986 | 0.713 | 0.779 | 0.656 | 0.581 | 1 | 77 | 0.985 | 0.675 | 0.810 | **0.656** | 0.577 | -0.000 | reproduced |
| Dual-Stream Gated | 23 | 0.987 | 0.829 | 0.730 | 0.710 | 0.634 | 1 | 99 | 0.987 | 0.719 | 0.801 | **0.681** | 0.602 | -0.029 | reproduced |
| TriEncoderCFMNet | 111 | 0.986 | 0.810 | 0.743 | 0.705 | 0.632 | 1 | 57 | 0.987 | 0.735 | 0.759 | **0.667** | 0.591 | -0.038 | close |

### 14.3 Bijie held-out test (278 images: 77 with landslides, 201 without)


#### 14.3 a. Bijie test, all models, pooled pixel metrics, threshold frozen from validation

Checkpoint and threshold chosen on the 554 validation images only; the test images are used once.

| Model | Seeds | Accuracy | Precision | Recall | F1 | IoU | F1 95% CI | F1 per landslide image | Image sensitivity | Image specificity | Image AUROC | Threshold | Best epoch / epochs |
|:--|--:|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| *Expected (good paper)* | - | *> 0.972 (predict-nothing floor)* | *>= 0.60* | *>= 0.60* | *>= 0.64 and > best baseline* | *>= 0.47* | *half-width <= 0.05; no overlap with best baseline* | *>= 0.55* | *>= 0.95 (ms val 0.955)* | *>= 0.88 (ms val 0.878)* | *>= 0.95 (ms val 0.956)* | *mid-range 0.2-0.8* | *converged before budget* |
| ***Paper regime*** (manuscript settings) | | | | | | | | | | | | | |
| UNet (baseline) | 2 | 0.985±0.001 | 0.741±0.003 | 0.736±0.032 | **0.738±0.017** | 0.585±0.022 | [0.681, 0.783] (seed mean) | 0.728±0.033 | 0.974±0.018 | 0.888±0.004 | 0.973±0.000 | 0.480±0.665 | 144/150, 134/150 |
| LinkNet (baseline) | 1 | 0.972 | 0.000 | 0.000 | **0.000** | 0.000 | [0.000, 0.000] | 0.000 | 0.000 | 1.000 | 0.643 | 0.010 | 1/150 |
| DeepLabV3+ (repo: DeepLabV3-R50) (baseline) | 2 | 0.991±0.001 | 0.843±0.029 | 0.852±0.019 | **0.847±0.024** | 0.735±0.037 | [0.806, 0.879] (seed mean) | 0.843±0.009 | 0.981±0.009 | 0.963±0.004 | 0.989±0.000 | 0.863±0.124 | 140/150, 73/150 |
| Transformer-UNet stand-in (baseline) | 1 | 0.980 | 0.626 | 0.684 | **0.654** | 0.485 | [0.576, 0.716] | 0.630 | 0.909 | 0.876 | 0.935 | 0.150 | 150/150 |
| Dual-Stream UNet (baseline) | 1 | 0.988 | 0.782 | 0.773 | **0.777** | 0.636 | [0.733, 0.817] | 0.767 | 0.974 | 0.910 | 0.962 | 0.075 | 134/150 |
| Dual-Stream Gated (DiGATe) (baseline) | 1 | 0.986 | 0.731 | 0.773 | **0.751** | 0.602 | [0.689, 0.801] | 0.737 | 0.948 | 0.930 | 0.965 | 0.950 | 67/150 |
| **TriEncoderCFMNet full (ours)** | 3 | 0.979±0.000 | 0.633±0.015 | 0.605±0.024 | **0.618±0.008** | 0.448±0.009 | [0.544, 0.682] (seed mean) | 0.557±0.027 | 0.870±0.039 | 0.799±0.040 | 0.907±0.009 | 0.173±0.220 | 145/150, 110/150, 111/150 |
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
| UNet (baseline) | 1 | 0.983 | 0.634 | 0.792 | **0.704** | 0.543 | [0.671, 0.733] | 0.568 | 0.946 | 0.782 | 0.857 | 0.950 | 178/200 |
| LinkNet (baseline) | 1 | 0.973 | 0.488 | 0.657 | **0.560** | 0.389 | [0.515, 0.602] | 0.488 | 0.973 | 0.436 | 0.670 | 0.950 | 194/200 |
| DeepLabV3+ (repo: DeepLabV3-R50) (baseline) | 1 | 0.983 | 0.652 | 0.745 | **0.696** | 0.533 | [0.668, 0.720] | 0.532 | 0.879 | 0.885 | 0.897 | 0.950 | 91/200 |
| Transformer-UNet stand-in (baseline) | 1 | 0.977 | 0.549 | 0.753 | **0.635** | 0.465 | [0.595, 0.671] | 0.509 | 0.910 | 0.731 | 0.845 | 0.950 | 177/200 |
| Dual-Stream UNet (baseline) | 1 | 0.984 | 0.666 | 0.776 | **0.717** | 0.559 | [0.688, 0.743] | 0.582 | 0.928 | 0.763 | 0.885 | 0.950 | 158/200 |
| Dual-Stream Gated (DiGATe) (baseline) | 1 | 0.984 | 0.679 | 0.762 | **0.718** | 0.560 | [0.689, 0.744] | 0.568 | 0.892 | 0.795 | 0.878 | 0.950 | 96/200 |
| **TriEncoderCFMNet full (ours)** | 1 | 0.984 | 0.671 | 0.736 | **0.702** | 0.541 | [0.665, 0.734] | 0.559 | 0.910 | 0.750 | 0.885 | 0.500 | 57/200 |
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
| no velocity smoothness `no_vsmooth` | 1 | 0.984 | 0.679 | 0.731 | **0.704** | 0.543 | [0.668, 0.734] | 0.552 | 0.892 | 0.788 | 0.890 | 0.275 | 100/200 |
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
| UNet (baseline) | 1 | 0.980 | 0.468 | 0.571 | **0.514** | 0.346 | [0.470, 0.555] | 0.489 | 0.951 | 0.489 | 0.739 | 0.950 | 178/200 |
| LinkNet (baseline) | 1 | 0.979 | 0.444 | 0.468 | **0.455** | 0.295 | [0.417, 0.495] | 0.400 | 0.896 | 0.322 | 0.603 | 0.950 | 194/200 |
| DeepLabV3+ (repo: DeepLabV3-R50) (baseline) | 1 | 0.983 | 0.543 | 0.481 | **0.510** | 0.342 | [0.460, 0.557] | 0.439 | 0.808 | 0.761 | 0.800 | 0.950 | 91/200 |
| Transformer-UNet stand-in (baseline) | 1 | 0.983 | 0.578 | 0.373 | **0.454** | 0.293 | [0.394, 0.508] | 0.382 | 0.806 | 0.739 | 0.836 | 0.950 | 177/200 |
| Dual-Stream UNet (baseline) | 1 | 0.984 | 0.582 | 0.614 | **0.598** | 0.426 | [0.549, 0.642] | 0.503 | 0.924 | 0.708 | 0.855 | 0.950 | 158/200 |
| Dual-Stream Gated (DiGATe) (baseline) | 1 | 0.985 | 0.613 | 0.608 | **0.611** | 0.439 | [0.558, 0.660] | 0.502 | 0.894 | 0.750 | 0.846 | 0.950 | 96/200 |
| **TriEncoderCFMNet full (ours)** | 1 | 0.985 | 0.596 | 0.658 | **0.625** | 0.455 | [0.574, 0.668] | 0.466 | 0.854 | 0.777 | 0.874 | 0.500 | 57/200 |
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
| no velocity smoothness `no_vsmooth` | 1 | 0.985 | 0.602 | 0.639 | **0.620** | 0.449 | [0.570, 0.659] | 0.450 | 0.810 | 0.811 | 0.862 | 0.275 | 100/200 |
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
| UNet (baseline) | 2 | 0.918±0.003 | 0.215±0.005 | 0.176±0.010 | **0.194±0.004** | 0.107±0.002 | [0.167, 0.219] (seed mean) | 0.213±0.003 | 0.769±0.012 | 0.420±0.053 | 0.635±0.011 | 0.480±0.665 | - | 0.201±0.007 | 0.26 |
| LinkNet (baseline) | 1 | 0.944 | 0.000 | 0.000 | **0.000** | 0.000 | [0.000, 0.000] | 0.000 | 0.000 | 1.000 | 0.524 | 0.010 | - | 0.000 | - |
| DeepLabV3+ (repo: DeepLabV3-R50) (baseline) | 2 | 0.930±0.002 | 0.250±0.001 | 0.124±0.012 | **0.166±0.011** | 0.090±0.006 | [0.130, 0.203] (seed mean) | 0.142±0.000 | 0.433±0.024 | 0.811±0.027 | 0.655±0.015 | 0.863±0.124 | - | 0.182±0.026 | 0.20 |
| Transformer-UNet stand-in (baseline) | 1 | 0.933 | 0.312 | 0.163 | **0.214** | 0.120 | [0.181, 0.253] | 0.194 | 0.672 | 0.563 | 0.637 | 0.150 | - | 0.228 | 0.33 |
| Dual-Stream UNet (baseline) | 1 | 0.882 | 0.146 | 0.233 | **0.180** | 0.099 | [0.156, 0.201] | 0.243 | 0.853 | 0.261 | 0.583 | 0.075 | - | 0.180 | 0.23 |
| Dual-Stream Gated (DiGATe) (baseline) | 1 | 0.926 | 0.273 | 0.200 | **0.231** | 0.131 | [0.189, 0.267] | 0.195 | 0.609 | 0.706 | 0.663 | 0.950 | - | 0.237 | 0.31 |
| **TriEncoderCFMNet full (ours)** - paper regime | 3 | 0.925±0.006 | 0.252±0.020 | 0.177±0.021 | **0.207±0.007** | 0.115±0.004 | [0.176, 0.239] (seed mean) | 0.186±0.007 | 0.801±0.010 | 0.473±0.027 | 0.714±0.014 | 0.173±0.220 | - | 0.218±0.000 | 0.33 |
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
| UNet (baseline) | 2 | 0.950±0.001 | 0.099±0.013 | 0.243±0.049 | **0.141±0.021** | 0.076±0.012 | [0.097, 0.188] (seed mean) | 0.326±0.024 | 0.866±0.038 | 0.420±0.053 | 0.714±0.042 | 0.480±0.665 | - |
| LinkNet (baseline) | 1 | 0.983 | 0.000 | 0.000 | **0.000** | 0.000 | [0.000, 0.000] | 0.000 | 0.000 | 1.000 | 0.647 | 0.010 | - |
| DeepLabV3+ (repo: DeepLabV3-R50) (baseline) | 2 | 0.963±0.002 | 0.105±0.011 | 0.158±0.003 | **0.126±0.009** | 0.067±0.005 | [0.068, 0.191] (seed mean) | 0.235±0.012 | 0.616±0.038 | 0.811±0.027 | 0.780±0.009 | 0.863±0.124 | - |
| Transformer-UNet stand-in (baseline) | 1 | 0.968 | 0.146 | 0.187 | **0.164** | 0.089 | [0.106, 0.223] | 0.290 | 0.732 | 0.563 | 0.692 | 0.150 | - |
| Dual-Stream UNet (baseline) | 1 | 0.904 | 0.056 | 0.298 | **0.094** | 0.050 | [0.064, 0.131] | 0.329 | 0.946 | 0.261 | 0.643 | 0.075 | - |
| Dual-Stream Gated (DiGATe) (baseline) | 1 | 0.959 | 0.143 | 0.291 | **0.192** | 0.106 | [0.131, 0.258] | 0.334 | 0.732 | 0.706 | 0.725 | 0.950 | - |
| **TriEncoderCFMNet full (ours)** - paper regime | 3 | 0.962±0.004 | 0.156±0.012 | 0.284±0.037 | **0.201±0.013** | 0.112±0.008 | [0.142, 0.258] (seed mean) | 0.321±0.020 | 0.863±0.027 | 0.473±0.027 | 0.780±0.013 | 0.173±0.220 | - |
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
| UNet (baseline) | 2 | 0.839±0.007 | 0.502±0.043 | 0.243±0.049 | **0.324±0.035** | 0.194±0.025 | [0.239, 0.405] (seed mean) | 0.326±0.024 | 0.866±0.038 | 0.000±0.000 | - | 0.480±0.665 | - |
| LinkNet (baseline) | 1 | 0.840 | 0.000 | 0.000 | **0.000** | 0.000 | [0.000, 0.000] | 0.000 | 0.000 | 0.000 | - | 0.010 | - |
| DeepLabV3+ (repo: DeepLabV3-R50) (baseline) | 2 | 0.845±0.002 | 0.559±0.027 | 0.158±0.003 | **0.246±0.007** | 0.140±0.004 | [0.151, 0.356] (seed mean) | 0.235±0.012 | 0.616±0.038 | 0.000±0.000 | - | 0.863±0.124 | - |
| Transformer-UNet stand-in (baseline) | 1 | 0.848 | 0.582 | 0.187 | **0.283** | 0.165 | [0.198, 0.378] | 0.290 | 0.732 | 0.000 | - | 0.150 | - |
| Dual-Stream UNet (baseline) | 1 | 0.827 | 0.439 | 0.298 | **0.355** | 0.216 | [0.280, 0.438] | 0.329 | 0.946 | 0.000 | - | 0.075 | - |
| Dual-Stream Gated (DiGATe) (baseline) | 1 | 0.844 | 0.521 | 0.291 | **0.374** | 0.230 | [0.269, 0.474] | 0.334 | 0.732 | 0.000 | - | 0.950 | - |
| **TriEncoderCFMNet full (ours)** - paper regime | 3 | 0.847±0.008 | 0.550±0.052 | 0.284±0.037 | **0.372±0.028** | 0.229±0.021 | [0.284, 0.449] (seed mean) | 0.321±0.020 | 0.863±0.027 | 0.000±0.000 | - | 0.173±0.220 | - |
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
| Dual-Stream UNet - baseline | 1 | 0.180 | **0.175** | 0.156 | 0.199 | 0.096 | 0.595 | +0.005 |
| Dual-Stream Gated (DiGATe) - baseline | 1 | 0.231 | **0.231** | 0.272 | 0.201 | 0.131 | 0.677 | -0.000 |
| **TriEncoderCFMNet full (ours)** - paper regime | 3 | 0.207±0.007 | **0.073±0.076** | 0.161±0.093 | 0.051±0.057 | 0.039±0.041 | 0.607±0.098 | +0.134 |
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
| full, paper regime, Bijie test, `aux` | 3 | 0.979±0.000 | 0.633±0.015 | 0.605±0.024 | **0.618±0.008** | 0.448±0.009 | [0.544, 0.682] (seed mean) | 0.557±0.027 | 0.870±0.039 | 0.799±0.040 | 0.907±0.009 | 0.173±0.220 | 145/150, 110/150, 111/150 |
| full, paper regime, Bijie test, `released` | 3 | 0.978±0.002 | 0.618±0.033 | 0.527±0.046 | **0.568±0.035** | 0.397±0.035 | [0.496, 0.634] (seed mean) | 0.514±0.051 | 0.876±0.039 | 0.699±0.045 | 0.894±0.018 | 0.483±0.399 | 145/150, 110/150, 111/150 |
| full, paper regime, Bijie test, `inverse` | 3 | 0.979±0.000 | 0.642±0.001 | 0.594±0.011 | **0.617±0.006** | 0.446±0.006 | [0.546, 0.682] (seed mean) | 0.555±0.026 | 0.868±0.029 | 0.794±0.014 | 0.908±0.008 | 0.118±0.179 | 145/150, 110/150, 111/150 |
| full, paper regime, L4S official test, `aux` | 1 | 0.985 | 0.596 | 0.658 | **0.625** | 0.455 | [0.574, 0.668] | 0.466 | 0.854 | 0.777 | 0.874 | 0.500 | 57/200 |
| full, paper regime, L4S official test, `released` | 1 | 0.969 | 0.353 | 0.744 | **0.479** | 0.315 | [0.435, 0.519] | 0.374 | 0.998 | 0.052 | 0.843 | 0.950 | 57/200 |
| full, paper regime, L4S official test, `inverse` | 1 | 0.985 | 0.597 | 0.658 | **0.626** | 0.456 | [0.575, 0.669] | 0.464 | 0.851 | 0.780 | 0.877 | 0.050 | 57/200 |
| full, pilot regime, Bijie test, `aux` | 3 | 0.972±0.001 | 0.499±0.010 | 0.535±0.007 | **0.516±0.008** | 0.348±0.008 | [0.439, 0.583] (seed mean) | 0.505±0.009 | 0.909±0.039 | 0.723±0.006 | 0.908±0.011 | 0.200±0.156 | 32/40, 40/40, 40/40 |
| full, pilot regime, Bijie test, `released` | 3 | 0.925±0.082 | 0.387±0.231 | 0.514±0.282 | **0.350±0.117** | 0.216±0.083 | [0.285, 0.418] (seed mean) | 0.412±0.024 | 0.899±0.101 | 0.409±0.365 | 0.851±0.045 | 0.323±0.543 | 32/40, 40/40, 40/40 |
| full, pilot regime, Bijie test, `inverse` | 3 | 0.972±0.002 | 0.493±0.029 | 0.510±0.006 | **0.501±0.012** | 0.335±0.011 | [0.424, 0.569] (seed mean) | 0.496±0.005 | 0.894±0.023 | 0.608±0.116 | 0.890±0.016 | 0.017±0.012 | 32/40, 40/40, 40/40 |
| full, pilot regime, L4S official test, `aux` | 2 | 0.984±0.000 | 0.566±0.005 | 0.648±0.022 | **0.604±0.007** | 0.433±0.007 | [0.559, 0.646] (seed mean) | 0.470±0.018 | 0.879±0.037 | 0.731±0.000 | 0.890±0.005 | 0.125±0.071 | 35/40, 39/40 |
| full, pilot regime, L4S official test, `released` | 2 | 0.502±0.682 | 0.294±0.390 | 0.815±0.259 | **0.318±0.398** | 0.223±0.289 | [0.292, 0.344] (seed mean) | 0.253±0.288 | 0.924±0.108 | 0.368±0.520 | 0.870±0.027 | 0.015±0.007 | 35/40, 39/40 |
| full, pilot regime, L4S official test, `inverse` | 2 | 0.984±0.000 | 0.582±0.018 | 0.633±0.038 | **0.606±0.007** | 0.434±0.008 | [0.559, 0.650] (seed mean) | 0.464±0.024 | 0.865±0.055 | 0.765±0.031 | 0.896±0.008 | 0.010±0.000 | 35/40, 39/40 |
<!-- END AUTO:metrics -->

---

# Part III: architectures, run configurations, the paper's result tables, and what every number must show (added 2026-12-13)

Part III is the plan for the results section of the resubmitted paper.
* **Section 15:** exactly what each network is and how each run is configured: our model, every ablation variant, every baseline, and the Sikkim zero-shot test.
* **Section 16:** the paper's tables, laid out in their final format and left **empty**. They are filled only from finished runs (the auto-filled working tables are in section 14).
* **Section 17:** what every metric in every row is supposed to show, and what a successful result looks like. There are deliberately **no numbers**: the expectation is stated as a direction and a size class, judged against the full model's seed noise and confidence interval.

All metrics are those of the manuscript's Bijie and Landslide4Sense tables: **Best Epoch, Accuracy, Precision, Recall, F1, IoU**. The manuscript's presence-detection table adds **Sensitivity, Specificity, False-alarm rate and Image AUROC**.
* **Every row is measured the same way:** every model, every ablation, every dataset, including Sikkim. Pooled pixel counts, checkpoint and threshold chosen on validation only, test touched once (section M).
* **Only change from the manuscript:** the manuscript's numbers were best-epoch *validation* scores averaged per image. They are kept only in the supplementary verification table (Table S1).

## 15. Architecture and configuration of every model

### 15.1 TriEncoderCFMNet (full model), layer by layer

Input: three co-registered 256 x 256 tensors per sample. Every channel is min-max normalised per tile.

| Stream | Bijie input | Landslide4Sense input |
|:--|:--|:--|
| RGB stream | R, G, B (3 ch, TripleSat 0.8 m) | Sentinel-2 B4, B3, B2 (3 ch, 10 m, resized 128 -> 256) |
| DEM stream | DEM (1 ch) | ALOS PALSAR DEM, band 14 (1 ch) |
| Context stream | R, G, B, DEM (4 ch) | R, G, B, NDVI, slope (band 13), DEM (band 14) (6 ch) |

| Block | Structure | Output |
|:--|:--|:--|
| **Pyramid encoder** (one per stream, `PyramidEncoder`, width w = 48) | stem 7x7 conv stride 4 + BN + ReLU -> 2 residual blocks (3x3-BN-ReLU-3x3-BN + skip) -> 3x3 conv stride 2 + 2 residual blocks -> 3x3 conv stride 2 + 2 residual blocks | 3 feature maps: 48 ch at 1/4, 96 ch at 1/8, 144 ch at 1/16 of the input |
| **DEM encoder extra** | a finite-difference slope magnitude sqrt(gx^2 + gy^2) is computed from the DEM inside the network and appended as a 2nd input channel | same three scales |
| **Trimodal gated fusion** (one per scale, `TrimodalGatedFusion`) | (1) stream weights: global average pool of the 3 concatenated maps -> 1x1 conv (3C -> max(8, C/8)) -> ReLU -> 1x1 conv to 3 -> softmax over streams; (2) mixed = sum of weight x stream; (3) spatial gamma: 1x1 conv 3C -> C, BN, ReLU, depthwise 7x7 conv, sigmoid; (4) output = BN(gamma * mixed + (1 - gamma) * mean of the streams) | fused maps 48 / 96 / 144 ch |
| **Auxiliary segmentation head** | 3x3 conv (48->48) + BN + ReLU + 1x1 conv to 1 on the 1/4-scale fused map, bilinear upsampling to 256 x 256 | `logits_aux` |
| **Conditional flow-matching branch** (`VelocityConditionalUNet`, hidden 80, time embedding 128) | predicts a velocity field v(x, t) on a 1-channel mask latent (the mask blurred with sigma 4). It is conditioned on the fused pyramid through FiLM at each scale and has a time embedding | velocity field |
| **Training of the flow branch** | z = latent of the true mask, eps ~ N(0,1), t ~ U(0,1), x_t = linear interpolation of z and eps; the FM residual is the error of v(x_t, t) against the straight-line target, plus a smoothness penalty between v(x_t, t) and v(x_t, t + 0.1) | two loss terms |
| **Inference** | `aux` mode: the auxiliary logits only (deterministic). `released` mode: K = 6 Euler steps from noise, untrained 1x1 read-out exactly as released, logits = aux + 0.5 x flow. `inverse` mode: the same with read-out x / sigma. 5 noise draws (seeds 1000-1004) for the flow modes; their pixel counts are averaged | probability map |

**Loss:**
L = 2.0 · Tversky(alpha 0.6 on FP, beta 0.4 on FN) + 1.0 · FM residual / 576 + 0.05 · velocity smoothness / 576 + 0.15 · geomorphological term.
* The 576 is max(1, (6·sigma)^2).
* The geomorphological term is mean(|grad m|^2 / (alpha + |grad DEM|)): it penalises mask edges on flat terrain.
* Because alpha > beta, the segmentation loss penalises false positives more than missed pixels, so the model is **precision-oriented by design**.

Parameters: 5,936,829 (Bijie, 4-channel context) and 5,941,533 (L4S, 6-channel context). Both are bit-identical to the released model (section 9.5).

### 15.2 Every ablation variant: what changes and what stays

Everything not listed in the "Change" column is identical to `full`: same inputs, same training regime, same seeds, same threshold rule.
"Seeds" is the number of training seeds in the paper regime: 3 for the 9 core variants, 1 for the others (the pilot regime had the same split).

| Group | Variant | Change from `full` (config in `variants.py`) | Streams | Fusion | CFM branch | Loss terms | Width | Params (Bijie) | Seeds | Question |
|:--|:--|:--|:--|:--|:--|:--|--:|--:|--:|:--|
| Reference | `full` | none | RGB, DEM, ctx | gated (softmax + spatial gamma) | yes | seg + FM + smooth + geo | 48 | 5,936,829 | 3 | reference |
| A. Streams | `no_rgb` | RGB encoder removed | DEM, ctx | gated, k = 2 | yes | all | 48 | 4,563,364 | 3 | is the dedicated optical encoder needed? |
| | `no_dem` | DEM(+slope) encoder removed | RGB, ctx | gated, k = 2 | yes | all | 48 | 4,565,716 | 3 | is the dedicated terrain encoder needed? |
| | `no_ctx` | context encoder removed | RGB, DEM | gated, k = 2 | yes | all | 48 | 4,561,012 | 3 | is the third stream needed? |
| | `rgb_only` | DEM and context encoders removed | RGB | none (k = 1, BN only) | yes | all | 48 | 3,138,748 | 1 | lower bound: optical only |
| | `ctx_only` | RGB and DEM encoders removed | ctx | none (k = 1) | yes | all | 48 | 3,141,100 | 1 | can the stacked context alone do it? |
| | `info_no_topo` | DEM and slope zeroed in **every** stream (input-level knock-out; architecture unchanged) | RGB, DEM (zeros), ctx (topo channels zero) | gated | yes | all (geo term sees a flat DEM) | 48 | 5,936,829 | 3 | is topographic information used at all? |
| B. Fusion | `fusion_mean` | gated fusion -> plain average of the streams | 3 | mean | yes | all | 48 | 5,812,828 | 3 | does learned fusion beat averaging? |
| | `fusion_concat` | gated fusion -> concat + 1x1 conv + BN + ReLU | 3 | concat | yes | all | 48 | 5,910,172 | 3 | does gating beat a learned linear mix? |
| | `fusion_channelgate` | spatial gamma removed, softmax stream weights kept | 3 | channel gate | yes | all | 48 | 5,825,373 | 1 | is the per-pixel gamma needed? |
| C. Flow matching | `aux_only` | velocity UNet and both flow losses removed | 3 | gated | **no** | seg + geo | 48 | 4,156,578 | 3 | does the CFM branch help at all? |
| | `fm_loss_off` | velocity UNet kept but trained with lambda_fm = lambda_v = 0 | 3 | gated | present, unsupervised | seg + geo | 48 | 5,936,829 | 1 | is it the FM *supervision* that helps, rather than the extra parameters? |
| D. Loss | `no_geo` | lambda_geo = 0 | 3 | gated | yes | seg + FM + smooth | 48 | 5,936,829 | 3 | does the geomorphological prior help? |
| | `no_vsmooth` | lambda_v = 0 | 3 | gated | yes | seg + FM + geo | 48 | 5,936,829 | 1 | does velocity smoothness matter? |
| | `bce_dice` | Tversky -> BCE + Dice | 3 | gated | yes | BCE+Dice + FM + smooth + geo | 48 | 5,936,829 | 1 | is the Tversky choice justified? |
| | `tversky_sym` | alpha = beta = 0.5 (= Dice) | 3 | gated | yes | all | 48 | 5,936,829 | 1 | does the FP weighting matter? |
| E. Capacity | `width24` | pyramid width 24 | 3 | gated | yes | all | 24 | 2,756,465 | 1 | is the model capacity-limited? |
| | `width64` | pyramid width 64 | 3 | gated | yes | all | 64 | 9,198,949 | 1 | does more capacity help? |
| | `no_dem_slope` | DEM encoder without the internal slope channel | 3 | gated | yes | all | 48 | 5,934,477 | 1 | is the hand-made slope channel needed? |

On Landslide4Sense every variant that keeps the context encoder has 4,704 more parameters (6-channel instead of 4-channel stem).

### 15.3 Every baseline: architecture, inputs and loss

| Manuscript name | What is actually trained (`ablation_study/baseline_models`) | Encoder / decoder | Pretrained | Input, Bijie | Input, L4S | Params | Loss |
|:--|:--|:--|:--|:--|:--|--:|:--|
| UNet | `UNetBaseline`, base 32 | 4 conv blocks (32-64-128-256) + bottleneck 512, 4 up blocks with skips | no | RGB (3) | B4, B3, B2, B11, B12, B8A (6) | 7,763,041 (L4S 7,763,905) | Tversky(alpha 0.3 on FP, beta 0.7 on FN) |
| LinkNet | `LinkNetBaseline`, base 32 | 4 strided convs, 4 transposed convs | no | RGB | RGB | 564,833 | same |
| DeepLabV3+ | torchvision `deeplabv3_resnet50` (**DeepLabV3, not V3+**) | ResNet-50 + ASPP, no V3+ decoder | **no** | RGB | B8 (NIR), B3, B2 | 39,633,729 | same |
| TransUNet, ShapeFormer, RMAU-Net, DEP-UNet, EMR-HRNet, GMNet | **one** `TransformerUNetBaseline` for all six | the UNet above + 4-head self-attention at the bottleneck | no | RGB | RGB | 9,864,801 | same |
| Dual-Stream UNet | `DualStreamUNetBaseline` | two UNets (base 16): RGB stream and terrain stream, 16-ch outputs concatenated + 1x1 head | no | RGB / DEM x3 | RGB / NDVI, slope, DEM | 3,885,697 | same |
| Dual-Stream Gated (DiGATe) | `DualStreamGateNet` | two EfficientNet-B4 towers + GateFuse + TransUp / UpFlex decoder, deep supervision | **ImageNet, frozen encoders** | RGB / DEM x3 | RGB / NDVI, slope, DEM | 34,721,947 total, 1,237,515 trainable | Tversky + 0.6/0.4 deep supervision + 1e-3 gate regulariser |

Baseline Tversky weights (alpha 0.3, beta 0.7) penalise **missed pixels** more than false alarms, the opposite of ours. In every table, baselines are therefore expected to sit at higher recall and lower precision than TriEncoderCFMNet. That is a property of the losses, not of the architectures, and the paper must say so.

### 15.4 Training configuration of every run

| Setting | TriEncoderCFMNet and all ablations (paper regime) | Baselines, paper regime (main) | Baselines, repo regime (only if verification fails) |
|:--|:--|:--|:--|
| Script | `run_variant.py --regime paper` | `baselines/run_baseline.py --regime paper` | `baselines/run_baseline.py --regime repo` |
| Epochs | Bijie 150, L4S 200, no early stop | Bijie 150, L4S 200 | 100 |
| Batch | 8 | 8 | 32 |
| Optimiser | AdamW, lr 3e-4, wd 1e-4 | AdamW, lr 3e-4, wd 1e-4 | Adam, lr 3e-4, wd 1e-4 |
| Schedule | ReduceLROnPlateau on val pooled F1: factor 0.5, patience 15, cooldown 3, min lr 1e-7 | same | none |
| Gradient clipping | 1.0 | 1.0 | none |
| Precision | FP32 | FP32 | FP32 |
| Augmentation | `AugmentTripleStream(p 0.5)` | `Augment2D` / `AugmentDual2D` (p 0.5: flips, Gaussian noise, CLAHE) | same as paper regime |
| Checkpoint | best val pooled F1 after threshold sweep | same | same (manuscript metric also tracked) |
| Threshold grid | {0.01, 0.02, 0.03, 0.05, 0.075, ..., 0.95}, chosen on val, frozen | same | same |
| Split | 70/20/10, split seed 42 (Bijie 1,941 / 554 / 278; L4S 2,660 / 760 / 379 + official test 800) | same | same |
| Training seeds | 0, 1, 2 (core variants); 0 (others); L4S full: 0 | Bijie 0, 1, 2; L4S 0 | as needed |
| Logged for verification | manuscript metric at thr 0.6 (`val_repo_metric_thr06`) | manuscript metric at thr 0.5, val batch 32 | same |
| Hardware | 1 x Quadro RTX 5000 (16 GB), shared by up to 4 jobs | same | same |

### 15.5 Sikkim zero-shot test configuration

| Item | Setting |
|:--|:--|
| Models tested | the Bijie-trained checkpoint of every model (best validation epoch), every seed: TriEncoderCFMNet full, every ablation variant, every baseline |
| Training on Sikkim | **none**: 0 train and 0 validation images, no fine-tuning, no normalisation statistics from Sikkim, no threshold tuning on Sikkim |
| Test images | 714 chips, 256 x 256 px at about 1.06 m (Esri Wayback z17, mostly the 2014-12-03 release); 238 positives (Heijenk 2022 polygons), 476 negatives |
| DEM | Copernicus GLO-30, resampled to the chip grid (Bijie used its own DEM) |
| Inputs, ours | RGB stream = chip RGB; DEM stream = DEM; context = RGB ‖ DEM (4 ch, same order as Bijie); per-channel min-max per chip |
| Inputs, baselines | single-stream: RGB min-max; dual-stream: RGB / DEM repeated x3 (as on Bijie) |
| Threshold | the one chosen on **Bijie validation** for that checkpoint, frozen |
| Inference modes, ours | `aux` (main), `released` and `inverse` (5 noise draws each, counts averaged) |
| Subsets reported | all 714; QC subset (56 visible positives + 476 negatives, pre-registered visibility rule); positives only (238); QC positives only (56) |
| Extra tests | **DEM off**: ours zeroes DEM and slope in every stream; dual-stream baselines zero the terrain stream. **Oracle threshold**: best F1 if the threshold were tuned on Sikkim, reported only as an upper bound |
| Uncertainty | 95 % CI from 500 bootstrap resamples of chips; mean ± sd over training seeds |
| Script | `crossregion/eval_crossregion.py` (ours), the `sikkim` block of `baselines/run_baseline.py` (baselines) |

### 15.6 Order of work and the gates between steps

1. **Train** every model on Bijie and Landslide4Sense in the paper regime (15.4).
2. **Verify** against the manuscript (Table S1): the retrained model's best-epoch validation score in the manuscript's own metric must be within 0.03 F1 of the manuscript ("reproduced") or within 0.06 ("close").
   * A model that misses this is rerun in the repo regime.
   * If it still misses, it is reported as "not reproducible with the published code", not silently dropped.
3. **Test** in-domain: Bijie test, L4S split test, L4S official test (Tables 1-3, 7-9).
4. **Zero-shot Sikkim** only for models that passed step 2 (Tables 4-5, 10-11, 13). A model that failed is still evaluated but marked.
5. **Fill section 16** from `tables/ALL_METRICS.md` (`python tools/sync_ablation_doc.py`), never by hand.

**Status on 2026-12-13, 16:00 IST:**
* **TriEncoderCFMNet full, Bijie seed 0:** paper regime, at epoch ~107/150. Seeds 1-2 and the L4S run follow automatically (`queue_full_paper.sh`).
* **Baselines:** retraining in the paper regime (`baselines/queue_baselines_retry.sh`).
  * LinkNet has finished on both datasets. On Bijie it collapsed: it never predicts a landslide.
  * DiGATe seed 0 is training on both datasets, and UNet Bijie seed 0 is training.
  * The rest are queued; they restarted after the out-of-memory crashes.
* **Remaining paper-regime ablations:** resume after these runs.

## 16. The paper's result tables (empty templates)

**Formatting rules for every table:**
* **Values:** 3 decimals. Mean ± sd over training seeds where there are 3 seeds; a single-seed row is marked with a dagger (†).
* **Highlighting:** best value per column in **bold**, second best underlined. ↑ means higher is better, ↓ lower is better.
* **Best Epoch:** the mean best validation epoch over seeds, with the epoch budget in the caption.
* **Every caption states:** pooled pixel metrics on the named test set, checkpoint and threshold chosen on validation only, threshold frozen.
* **Abbreviations:** P = precision, R = recall, IoU = intersection over union, Sens = image sensitivity, Spec = image specificity, FAR = false-alarm rate = 1 - Spec, AUROC = image-level area under the ROC curve.

### Table 1. Bijie City Landslide Dataset: held-out test set (278 images: 77 landslide, 201 non-landslide)

| Model | Input | Params (M) | Best Epoch | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ |
|:--|:--|--:|--:|:--:|:--:|:--:|:--:|:--:|
| UNet | RGB | 7.76 | | | | | | |
| LinkNet | RGB | 0.56 | | | | | | |
| DeepLabV3 (ResNet-50) | RGB | 39.63 | | | | | | |
| Transformer-UNet ‡ | RGB | 9.86 | | | | | | |
| Dual-Stream UNet | RGB + DEM | 3.89 | | | | | | |
| Dual-Stream Gated (DiGATe) | RGB + DEM | 34.72 (1.24 trainable) | | | | | | |
| **TriEncoderCFMNet (ours)** | RGB + DEM + context | 5.94 | | | | | | |

‡ One shared architecture behind the manuscript's TransUNet / ShapeFormer / RMAU-Net / DEP-UNet / EMR-HRNet / GMNet rows. Either each is replaced by its original implementation, or the six rows are merged into this one and disclosed.
Caption: 150-epoch budget, 3 training seeds, threshold chosen on the 554 validation images.

### Table 2. Landslide4Sense: held-out split test (379 patches: 223 landslide, 156 non-landslide)

| Model | Input | Params (M) | Best Epoch | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ |
|:--|:--|--:|--:|:--:|:--:|:--:|:--:|:--:|
| UNet | B4-B3-B2, B11, B12, B8A | 7.76 | | | | | | |
| LinkNet | RGB | 0.56 | | | | | | |
| DeepLabV3 (ResNet-50) | NIR-G-B | 39.63 | | | | | | |
| Transformer-UNet ‡ | RGB | 9.86 | | | | | | |
| Dual-Stream UNet | RGB + NDVI/slope/DEM | 3.89 | | | | | | |
| Dual-Stream Gated (DiGATe) | RGB + NDVI/slope/DEM | 34.72 (1.24) | | | | | | |
| **TriEncoderCFMNet (ours)** | RGB + DEM + context (6 ch) | 5.94 | | | | | | |

Caption: 200-epoch budget, training seed 0 (†) unless extended; threshold chosen on the 760 validation patches.

### Table 3. Landslide4Sense: official test set (800 patches: 536 landslide, 264 non-landslide; never used for any choice)

| Model | Input | Params (M) | Best Epoch | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ |
|:--|:--|--:|--:|:--:|:--:|:--:|:--:|:--:|
| UNet | B4-B3-B2, B11, B12, B8A | 7.76 | | | | | | |
| LinkNet | RGB | 0.56 | | | | | | |
| DeepLabV3 (ResNet-50) | NIR-G-B | 39.63 | | | | | | |
| Transformer-UNet ‡ | RGB | 9.86 | | | | | | |
| Dual-Stream UNet | RGB + NDVI/slope/DEM | 3.89 | | | | | | |
| Dual-Stream Gated (DiGATe) | RGB + NDVI/slope/DEM | 34.72 (1.24) | | | | | | |
| **TriEncoderCFMNet (ours)** | RGB + DEM + context (6 ch) | 5.94 | | | | | | |
| *Reference: U-Net, Ghorbanzadeh et al. 2022* | 14 bands | - | - | - | *0.799* | *0.622* | *0.699* | - |
| *Reference: ResU-Net, Ghorbanzadeh et al. 2022* | 14 bands | - | - | - | *0.761* | *0.677* | *0.717* | - |

The two reference rows are published numbers from the Landslide4Sense paper (Table I; different training protocol). They are shown for context only, in italics, and never bolded.

### Table 4. Zero-shot transfer to Sikkim, NE India (714 chips: 238 landslide, 476 non-landslide), all models trained on Bijie only

| Model | Best Epoch (Bijie) | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | Transfer ratio (F1 Sikkim / F1 Bijie) ↑ |
|:--|--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | | | | | | | |
| LinkNet | | | | | | | |
| DeepLabV3 (ResNet-50) | | | | | | | |
| Transformer-UNet ‡ | | | | | | | |
| Dual-Stream UNet | | | | | | | |
| Dual-Stream Gated (DiGATe) | | | | | | | |
| **TriEncoderCFMNet (ours)** | | | | | | | |

Caption: threshold frozen from Bijie validation; no Sikkim image used for training, tuning or normalisation; 3 training seeds.

### Table 5. Zero-shot Sikkim, visibility-QC subset (532 chips: 56 landslides with a visible scar + 476 non-landslide)

| Model | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 on QC positives only (56) ↑ |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | | | | | | |
| LinkNet | | | | | | |
| DeepLabV3 (ResNet-50) | | | | | | |
| Transformer-UNet ‡ | | | | | | |
| Dual-Stream UNet | | | | | | |
| Dual-Stream Gated (DiGATe) | | | | | | |
| **TriEncoderCFMNet (ours)** | | | | | | |

### Table 6. Image-level landslide presence detection (an image is flagged if >= 20 pixels are predicted landslide)

| Model | Bijie test: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | L4S official: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | Sikkim (all): Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | | | | | | | | | | | | |
| LinkNet | | | | | | | | | | | | |
| DeepLabV3 (ResNet-50) | | | | | | | | | | | | |
| Transformer-UNet ‡ | | | | | | | | | | | | |
| Dual-Stream UNet | | | | | | | | | | | | |
| Dual-Stream Gated (DiGATe) | | | | | | | | | | | | |
| **TriEncoderCFMNet (ours)** | | | | | | | | | | | | |

Image counts (landslide / non-landslide): Bijie test 77 / 201, L4S official 536 / 264, Sikkim 238 / 476. This table replaces the manuscript's presence table, which reported TriEncoderCFMNet on validation only.

### Tables 7-11. Ablation study: one table per evaluation set, identical rows and columns

These are the condensed tables for the main text. The complete per-dataset, per-regime sets, with the dataset-specific rows and expectations, are in section 18.

The same template is used five times:
* **Table 7:** Bijie test.
* **Table 8:** L4S split test.
* **Table 9:** L4S official test.
* **Table 10:** Sikkim, all 714 chips (Bijie-trained variants).
* **Table 11:** Sikkim QC subset.

ΔF1 and ΔIoU are differences from the `full` row of the same table. A Δ is shown in bold only when it lies outside the full model's seed spread (± 2 sd) *and* its 95 % CI.

| Group | Variant | What is removed or changed | Params (M) | Seeds | Best Epoch | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | ΔF1 | ΔIoU |
|:--|:--|:--|--:|--:|--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| — | **Full TriEncoderCFMNet** | nothing | 5.94 | 3 | | | | | | | — | — |
| A. Streams | w/o RGB encoder | optical encoder | 4.56 | 3 | | | | | | | | |
| | w/o DEM encoder | terrain encoder (+ slope) | 4.57 | 3 | | | | | | | | |
| | w/o context encoder | third stream | 4.56 | 3 | | | | | | | | |
| | RGB encoder only | DEM and context encoders | 3.14 | 1† | | | | | | | | |
| | Context encoder only | RGB and DEM encoders | 3.14 | 1† | | | | | | | | |
| | No topography | DEM and slope zeroed in every stream | 5.94 | 3 | | | | | | | | |
| B. Fusion | Mean fusion | gated fusion → average | 5.81 | 3 | | | | | | | | |
| | Concat fusion | gated fusion → concat + 1x1 conv | 5.91 | 3 | | | | | | | | |
| | Channel-gate fusion | spatial gamma | 5.83 | 1† | | | | | | | | |
| C. Flow matching | No CFM branch | velocity UNet + FM losses | 4.16 | 3 | | | | | | | | |
| | CFM loss off | FM and smoothness supervision | 5.94 | 1† | | | | | | | | |
| D. Loss | No geomorphological term | lambda_geo = 0 | 5.94 | 3 | | | | | | | | |
| | No velocity smoothness | lambda_v = 0 | 5.94 | 1† | | | | | | | | |
| | BCE + Dice | Tversky → BCE + Dice | 5.94 | 1† | | | | | | | | |
| | Symmetric Tversky | alpha = beta = 0.5 | 5.94 | 1† | | | | | | | | |
| E. Capacity | Width 24 | pyramid width 48 → 24 | 2.76 | 1† | | | | | | | | |
| | Width 64 | pyramid width 48 → 64 | 9.20 | 1† | | | | | | | | |
| | No slope channel | Sobel slope in DEM encoder | 5.93 | 1† | | | | | | | | |

Captions:
* Table 7: "Bijie test, 150-epoch budget".
* Tables 8-9: "Landslide4Sense, 200-epoch budget; parameters +0.005 M for variants with the 6-channel context stream".
* Tables 10-11: "Bijie-trained checkpoints, threshold frozen from Bijie validation".

### Table 12. Ablation study: image-level detection

| Variant | Bijie test: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | L4S official: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | Sikkim (all): Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Full TriEncoderCFMNet** | | | | | | | | | | | | |
| w/o RGB encoder | | | | | | | | | | | | |
| w/o DEM encoder | | | | | | | | | | | | |
| w/o context encoder | | | | | | | | | | | | |
| RGB encoder only † | | | | | | | | | | | | |
| Context encoder only † | | | | | | | | | | | | |
| No topography | | | | | | | | | | | | |
| Mean fusion | | | | | | | | | | | | |
| Concat fusion | | | | | | | | | | | | |
| Channel-gate fusion † | | | | | | | | | | | | |
| No CFM branch | | | | | | | | | | | | |
| CFM loss off † | | | | | | | | | | | | |
| No geomorphological term | | | | | | | | | | | | |
| No velocity smoothness † | | | | | | | | | | | | |
| BCE + Dice † | | | | | | | | | | | | |
| Symmetric Tversky † | | | | | | | | | | | | |
| Width 24 † | | | | | | | | | | | | |
| Width 64 † | | | | | | | | | | | | |
| No slope channel † | | | | | | | | | | | | |

### Table 13. Sikkim robustness: DEM removed at test time, and threshold calibration

| Model / variant | F1, DEM on ↑ | F1, DEM off ↑ | ΔF1 (off − on) | Precision, DEM off ↑ | Recall, DEM off ↑ | IoU, DEM off ↑ | AUROC, DEM off ↑ | F1, frozen threshold | F1, oracle threshold (upper bound) | Calibration gap |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Dual-Stream UNet | | | | | | | | | | |
| Dual-Stream Gated (DiGATe) | | | | | | | | | | |
| **Full TriEncoderCFMNet** | | | | | | | | | | |
| w/o DEM encoder | | | | | | | | | | |
| w/o context encoder | | | | | | | | | | |
| No topography | | | | | | | | | | |
| Mean fusion | | | | | | | | | | |
| No geomorphological term | | | | | | | | | | |

Single-stream baselines (UNet, LinkNet, DeepLabV3, Transformer-UNet) have no DEM input, so for them only the last three columns apply. They appear in the supplementary version of this table.

### Table S1 (supplementary). Verification: retrained models versus the manuscript, manuscript metric, best-epoch validation

| Model | Dataset | Manuscript: Best Epoch | Accuracy | Precision | Recall | F1 | IoU | Retrained: Best Epoch | Accuracy | Precision | Recall | F1 | IoU | ΔF1 | Verdict |
|:--|:--|--:|:--:|:--:|:--:|:--:|:--:|--:|:--:|:--:|:--:|:--:|:--:|:--:|:--|
| UNet | Bijie | 79 | 0.987 | 0.891 | 0.933 | 0.873 | 0.842 | | | | | | | | |
| DeepLabV3+ | Bijie | 92 | 0.989 | 0.929 | 0.966 | 0.927 | 0.899 | | | | | | | | |
| TransUNet (… five more rows) ‡ | Bijie | 89 | 0.983 | 0.889 | 0.908 | 0.845 | 0.815 | | | | | | | | |
| Dual-Stream UNet | Bijie | 58 | 0.986 | 0.902 | 0.928 | 0.875 | 0.843 | | | | | | | | |
| Dual-Stream Gated | Bijie | 99 | 0.988 | 0.928 | 0.929 | 0.897 | 0.869 | | | | | | | | |
| TriEncoderCFMNet | Bijie | 112 | 0.981 | 0.885 | 0.864 | 0.817 | 0.789 | | | | | | | | |
| UNet | L4S | 93 | 0.984 | 0.795 | 0.719 | 0.680 | 0.611 | | | | | | | | |
| LinkNet | L4S | 99 | 0.973 | 0.487 | 0.735 | 0.431 | 0.359 | | | | | | | | |
| DeepLabV3+ | L4S | 85 | 0.984 | 0.789 | 0.749 | 0.710 | 0.636 | | | | | | | | |
| TransUNet (… five more rows) ‡ | L4S | 92 | 0.976 | 0.714 | 0.750 | 0.619 | 0.551 | | | | | | | | |
| Dual-Stream UNet | L4S | 95 | 0.986 | 0.713 | 0.779 | 0.656 | 0.581 | | | | | | | | |
| Dual-Stream Gated | L4S | 23 | 0.987 | 0.829 | 0.730 | 0.710 | 0.634 | | | | | | | | |
| TriEncoderCFMNet | L4S | 111 | 0.986 | 0.810 | 0.743 | 0.705 | 0.632 | | | | | | | | |

The manuscript columns are already filled: they are the published numbers from `paper_submission_bundle/*_best_validation_summary.csv`. All six stand-in rows are in section 14.2. Verdict: reproduced (|ΔF1| ≤ 0.03), close (≤ 0.06), or not reproduced.

### Table S2 (supplementary). TriEncoderCFMNet inference modes

| Evaluation set | Mode | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | Sens ↑ | Spec ↑ | AUROC ↑ |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Bijie test | aux head (deterministic) | | | | | | | | |
| | flow K = 6, released read-out | | | | | | | | |
| | flow K = 6, inverse read-out | | | | | | | | |
| L4S official test | aux head | | | | | | | | |
| | flow, released | | | | | | | | |
| | flow, inverse | | | | | | | | |
| Sikkim (all) | aux head | | | | | | | | |
| | flow, released | | | | | | | | |
| | flow, inverse | | | | | | | | |

## 17. What every metric in every row must show (no numbers; directions and size classes only)

### 17.1 Size classes used below

Every comparison is against the **full model of the same table** (same dataset, same regime). It is judged with two yardsticks of the full model: its seed spread (sd over 3 seeds) and its 95 % bootstrap CI.

| Class | Meaning |
|:--|:--|
| **large drop / large gain** | the difference exceeds 2 sd of the full model's seeds **and** the two 95 % CIs do not overlap |
| **small drop / small gain** | the difference exceeds 2 sd of seeds, but the CIs overlap |
| **no change** | the difference is within 2 sd of seeds |
| **↓ / ↑ / =** | direction only |

### 17.2 What each metric measures in this paper, and what success looks like

| Metric | What it measures here | What a successful result looks like | What a failure tells you |
|:--|:--|:--|:--|
| **Best Epoch** | when validation F1 peaked within the budget | peaks well inside the budget, with a flat curve afterwards. Similar across seeds. | peaking at epoch 1 = collapse (LinkNet on Bijie). Peaking in the last epochs = still improving, so the budget is too short |
| **Accuracy** | share of all pixels labelled correctly | clearly above the predict-nothing floor (Bijie test 0.972, Sikkim 0.944; section M). Accuracy differences between models are tiny and **must not be used to rank them** | accuracy at the floor = nothing detected |
| **Precision** | how many predicted landslide pixels are real | ours highest or tied highest: the Tversky alpha 0.6 > beta 0.4 makes the model precision-oriented. A rise in precision should not cost more recall than it gains | high precision with collapsing recall = an over-cautious threshold |
| **Recall** | how many real landslide pixels are found | balanced with precision (neither more than clearly above the other). Baselines, trained with beta 0.7, are expected to have higher recall than ours | low recall on Sikkim = the model does not recognise the new region's scars |
| **F1** | balance of precision and recall; the **headline** | ours > every baseline with non-overlapping CIs, in-domain; on Sikkim, ours keeps the largest share of its in-domain F1 | ours inside a baseline's CI = "comparable", not "better" |
| **IoU** | area overlap; always F1 / (2 − F1) | moves with F1. Reported because the landslide literature uses it | an IoU ranking different from F1 = a computation error |
| **Sensitivity** | share of landslide images raised as alarms | close to the manuscript's validation value: Bijie 0.955, L4S 0.905. The model rarely misses a landslide scene | far below on test = the validation number was optimistic |
| **Specificity / FAR** | share of clean images left quiet / false-alarm rate | high, close to the manuscript's 0.878 (Bijie) and 0.875 (L4S) | low specificity on Sikkim = alarms on every hillside, so the model is useless operationally |
| **AUROC** | threshold-free separation of landslide from clean images | well above 0.5. Ours ≥ baselines. Sikkim AUROC well above chance even when pixel F1 is low | AUROC near 0.5 = no detection skill |
| **Transfer ratio** | Sikkim F1 / Bijie test F1 | ours highest among all models. The geology-aware design (DEM stream, geomorphological prior) is supposed to carry across regions | ours not higher = the "geology-aware" claim does not survive transfer |
| **ΔF1 / ΔIoU (ablations)** | effect of removing one component | negative and in the predicted size class for components the paper claims as contributions | no change = the component is a design choice, not a contribution |

### 17.3 Ours versus baselines (Tables 1-6), row by row

| Row | Bijie test (Table 1) | L4S split / official (Tables 2-3) | Sikkim (Tables 4-5) | Image level (Table 6) |
|:--|:--|:--|:--|:--|
| UNet | a strong RGB reference. Below ours in F1. Recall ≥ ours (beta 0.7) | uses 6 spectral bands, so it can be close to ours. Ours must beat it beyond the CI to claim the topography streams add value | RGB only, so it is expected to lose much of its Bijie F1. Lower transfer ratio than ours | sensitivity similar; specificity below ours |
| LinkNet | weakest. Its collapse under the paper protocol is reported as is | weakest (manuscript and L4S paper agree) | weakest | weakest |
| DeepLabV3 (R50) | the manuscript's best Bijie baseline. **The comparison that decides the Bijie claim.** Ours must exceed it beyond the CI, or the claim becomes "comparable" | strong. Same rule | large backbone without pretraining: overfitting to Bijie appearance is expected, so a low transfer ratio | high AUROC in-domain; drops on Sikkim |
| Transformer-UNet ‡ | below UNet or similar (UNet + attention) | similar to UNet | similar to UNet | similar to UNet |
| Dual-Stream UNet | has DEM. Ours should beat it, which shows that the third stream and gated fusion add something beyond "RGB + DEM" | close to ours on L4S (it gets NDVI/slope/DEM too) | uses DEM, so it should transfer better than the RGB-only baselines | - |
| DiGATe | the strongest baseline on L4S in the manuscript. Frozen ImageNet encoders | **the comparison that decides the L4S claim** | pretrained features may transfer *better* than our from-scratch encoders. If DiGATe transfers better, the paper must say so | - |
| **Ours** | highest F1/IoU with non-overlapping CIs; highest precision; recall within reach of baselines | ≥ every baseline on the official test, and ≥ the L4S-paper U-Net/ResU-Net reference rows (context only) | highest F1 **and** highest transfer ratio. On the QC subset the gap to the all-chips score shows how much of the drop is label noise | sensitivity and specificity both high, close to the manuscript's validation values; highest AUROC |

### 17.4 Ablation rows (Tables 7-12): what each metric must do if the paper's claim is true

Columns: the expected change relative to `full`. In-domain means Bijie and L4S tables, unless one is singled out.

| Variant | What it tests (logic of the model) | F1 / IoU | Precision | Recall | Accuracy | Image level (Sens / Spec / AUROC) | Sikkim (Tables 10-11, 13) | Claim if as expected / if not |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| **Full** | reference | highest or tied highest in every table | highest of the 3-stream variants | balanced | above floor | highest AUROC | highest transfer ratio | - |
| w/o RGB encoder | the optical stream is claimed to carry texture and colour of fresh scars. The context stream still contains RGB, so the information is not gone, only the dedicated encoder | **small drop** (the information survives in context) | ↓ (bare soil, roads and riverbeds look like scars without optical texture) | = | = | Spec ↓ | small drop; on Sikkim, where optical appearance shifts most (sensor and date), the drop can be smaller than in-domain | as expected → "dedicated optical encoder adds texture". No change → "optical information is sufficient through the context stream" |
| w/o DEM encoder | the terrain stream is claimed to locate landslides on steep, failure-prone slopes | **small to large drop**, larger on L4S (10 m imagery: optical alone is weaker) than on Bijie (0.8 m) | ↓ (false alarms on flat bare land) | ↓ (misses on vegetated slopes) | = | Spec ↓ | large drop expected if terrain is the transferable cue, since terrain physics does not change across regions. A smaller drop is expected if the Copernicus DEM differs too much from Bijie's | as expected → "terrain stream is a contribution". No change → topography enters only through the context stream |
| w/o context encoder | on L4S the context stream carries NDVI, slope and DEM; on Bijie it is RGB ‖ DEM (redundant) | L4S: **large drop**; Bijie: no change | L4S ↓ | L4S ↓ (NDVI loss = vegetation removal, the main scar signal at 10 m) | = | L4S Sens ↓ | small drop (Bijie-trained context = RGB ‖ DEM, so largely redundant) | the third stream matters only where it adds new information (L4S). The paper must say that on Bijie it is redundant |
| RGB encoder only | lower bound: no terrain, no context | **largest drop of the stream group** on both datasets | ↓↓ (cannot tell scars from bare soil) | ↓ | = or ↓ | Spec ↓↓, AUROC ↓ | **largest drop**; lowest transfer ratio | supports the multimodal claim. If not → the multimodal design is not needed |
| Context encoder only | can the stacked channels alone do the job? | Bijie: large drop; L4S: small drop or no change | ↓ | = | = | ≈ full on L4S | drop | if close to full on L4S → separate encoders matter only on Bijie |
| No topography | information test: DEM and slope zeroed everywhere, architecture unchanged, so only information is removed | **drop larger than w/o DEM encoder** (slope also gone from context) | ↓ (flat-terrain false alarms) | ↓ | = | Spec ↓ | **large drop**. Its DEM-off score must equal its DEM-on score (sanity check: nothing left to remove) | as expected → "topography is informative", the core geology-aware claim. No change → the claim fails |
| Mean fusion | gated fusion is claimed to weight streams per scene and per pixel | **large drop** on Bijie; smaller on L4S | ↓ (cannot down-weight a noisy stream) | = or ↓ | = | AUROC ↓ | **large drop**: per-scene weighting should matter most when one stream (e.g. the DEM) shifts | as expected → fusion is a contribution |
| Concat fusion | gating versus an unconstrained learned mix | **drop** (smaller than mean fusion) | ↓ | = | = | slight ↓ | drop | as expected → gating beats a linear mix |
| Channel-gate fusion | is the per-pixel spatial gamma needed beyond per-stream weights? | small drop or no change | = | ↓ at landslide edges | = | = | small drop | no change → spatial gamma is a design detail, not a contribution |
| No CFM branch | the flow-matching branch is claimed to refine masks | **drop** if the CFM claim holds | = | ↓ (refinement recovers thin and partial scars) | = | = | drop | as expected → CFM is a contribution. No change or a gain (seen in the pilot) → **CFM must be removed from the claims** |
| CFM loss off | is it the FM supervision or just the extra parameters? | ≈ No CFM branch, and below full | = | ↓ | = | = | ≈ No CFM branch | if ≈ full → the extra parameters, not FM, explain any gain |
| No geomorphological term | the prior penalises mask edges on flat terrain | small drop | **↓** (more flat-terrain false alarms): the clearest signature | = or ↑ | = | Spec ↓ | **drop larger than in-domain**: a physical prior should help most where appearance changes | precision drop + Sikkim drop → the prior works. No change → present it as a regulariser, not a contribution |
| No velocity smoothness | small regulariser on the flow field | no change (aux mode) | = | = | = | = | no change | expected neutral. Matters only for the flow modes (Table S2) |
| BCE + Dice | asymmetric Tversky versus a standard loss | no change or small drop | **↓** (BCE+Dice does not favour precision) | ↑ | = | Spec ↓ | no change | precision drop → the asymmetric loss does what it claims. Equal F1 → it is a design preference |
| Symmetric Tversky | the 0.6 / 0.4 FP weighting specifically | no change | ↓ | ↑ | = | = | no change | same reading as BCE + Dice |
| Width 24 | is the model capacity-limited? | small drop | = | ↓ | = | = | small drop | small drop → width 48 is a sensible size |
| Width 64 | does more capacity help? | no change (saturation) | = | = | = | = | no change or drop (overfits Bijie appearance) | no change → the model is not capacity-limited, which supports the "lightweight" claim |
| No slope channel | the explicit Sobel slope inside the DEM encoder | small drop or no change | = | ↓ on steep scarps | = | = | small drop | no change → the network learns slope from the DEM itself |

### 17.5 Sikkim-specific readings (Tables 4, 5, 10, 11, 13)

| Quantity | What it measures | Successful result | What a failure means |
|:--|:--|:--|:--|
| F1, all chips | zero-shot segmentation in a new region, sensor and DEM | ours keeps at least half its Bijie F1 and is the highest of all models | below half → the claim must change to "zero-shot transfer with substantial degradation" |
| F1, QC subset vs all chips | how much of the drop comes from invisible or offset 2011 labels | QC subset ≥ all chips for every model; the gap is similar across models (it is a data property) | a gap that differs by model = something model-specific is happening |
| F1, QC positives only | outline quality where the scar is visible | clearly higher than the all-chips F1 | low → the model detects but cannot delineate in the new region |
| Image AUROC | detection without a threshold | well above chance for ours, and ≥ baselines | near chance → no transferable skill |
| Specificity | false alarms on clean Sikkim terrain | high; the 476 negatives are random hillsides | low → the model flags all steep terrain, so it has learned "slope" rather than "landslide" |
| DEM off − DEM on (Table 13) | reliance on a DEM whose source differs between regions | a drop for models that use the DEM (they do use it), but not a collapse to zero | collapse → the model depends on Bijie-specific DEM statistics, and transfer requires matched DEMs |
| Oracle − frozen F1 (calibration gap) | whether the threshold, not recognition, is the problem | small gap | large gap → recalibration is needed per region, and the paper must say so |
| Ranking of ablations on Sikkim versus in-domain | whether the ablation conclusions are stable | same ordering of the groups (streams, fusion, topography) as in Tables 7-9 | a different ordering → the conclusions are region-specific |

# Part IV: one complete set of ablation tables per dataset and per training regime (added 2026-12-13)

Section 16 gave a single ablation template reused for five evaluation sets. That is not enough: the model is trained
**separately** on Bijie and on Landslide4Sense, in **two** regimes (paper and pilot), and the same ablation removes
**different information** on the two datasets. Each dataset × regime therefore gets its own complete, empty set of
tables below, with its own `full` reference row, its own seeds and its own expectations. Nothing is ever compared
across sets except through the "same conclusion?" check in section 18.6.

| Set | Trained on | Regime | Evaluation sets | Tables |
|:--|:--|:--|:--|:--|
| B-P | Bijie | paper (main) | Bijie val, Bijie test, Sikkim all / QC / positives, Sikkim DEM-off | 18.2: B-P.1 - B-P.8 |
| B-R | Bijie | pilot (supplementary) | same as B-P | 18.3: B-R.1 - B-R.8 |
| L-P | Landslide4Sense | paper (main) | L4S val, L4S split test, L4S official test | 18.4: L-P.1 - L-P.6 |
| L-R | Landslide4Sense | pilot (supplementary) | same as L-P | 18.5: L-R.1 - L-R.6 |
| BL-B-P / BL-B-R | Bijie | baselines, paper / repo regime | Bijie val (verification), Bijie test, Sikkim | 18.7 |
| BL-L-P / BL-L-R | Landslide4Sense | baselines, paper / repo regime | L4S val (verification), split test, official test | 18.7 |
| X | Bijie → L4S | paper | L4S official test (optional) | 18.8 |

## 18. Per-dataset, per-regime ablation sets

### 18.1 What the analysis changed: dataset- and model-specific points the tables must carry

1. **The same ablation removes different information on the two datasets.**
   * Bijie's context stream is RGB ‖ DEM, a copy of the other two inputs.
   * L4S's context stream carries R, G, B, NDVI, slope (B13) and DEM (B14); NDVI exists **only** there.
   * Hence `no_ctx` is an architecture test on Bijie (no information lost) and an information test on L4S (NDVI and B13 lost).
   * `no_dem` removes the only explicit slope on Bijie, but on L4S DEM and slope still reach the model through B13 and B14.
   * `no_dem_slope` really removes the slope on Bijie and removes nothing on L4S.
   * Every set therefore has its own "information still available" column in its expectation table (B-P.8, L-P.6).
2. **Seeds are not yet balanced, and the Δ columns need them.**
   * On L4S the core variants are queued for 3 seeds in the paper regime (`jobs_paper.txt`), but `full` has only seed 0 (`queue_full_paper.sh`).
   * Without `full` seeds 1-2 on L4S there is no seed spread for the size classes of set L-P. **Full L4S seeds 1 and 2 must be added**; they are marked "1 → 3 required" in the tables.
   * Paper-regime Sikkim covers seed 0 of 12 variants. `full` is queued; seeds 1-2 of the core variants and the six extra variants need a further `crossregion/eval_crossregion.py --tag paper` run after training.
   * Pilot coverage, shown as it is:
     * L4S `full`, `no_rgb`, `no_dem` and `no_ctx` have 2 seeds.
     * `fusion_mean` and `fusion_concat` have seed 1 unfinished.
     * Bijie `no_vsmooth` was never run in the pilot.
3. **Only Bijie-trained models can be tested on Sikkim.**
   * An L4S-trained model needs NDVI (Sentinel-2 NIR) and the L4S slope band. Sikkim has RGB imagery and a Copernicus DEM only, at about 1 m instead of 10 m.
   * Feeding zeros or a fake NDVI would test the substitution, not the model. The L4S sets therefore have no Sikkim tables, and this is stated rather than left as a gap.
   * Only `rgb_only` and `no_ctx` are NDVI-free on L4S. A 10× resolution jump makes even them uninformative, and `full` could not be compared with them.
4. **L4S needs one extra row: `info_no_ndvi` (proposed, not yet trained).**
   * On L4S a drop in `no_ctx` mixes two causes, the loss of NDVI and the loss of B13.
   * `info_no_topo` zeroes slope and DEM but keeps NDVI.
   * Only an NDVI knock-out (zero channel 3 of the context stack, architecture unchanged) separates vegetation from terrain. That separation is exactly what a "geology-aware" claim must show on L4S.
   * It is a three-line change (`zero_info=("ndvi",)` → `ctx[:, 3] = 0`) and 3 training runs. It is not started without your approval, because the GPU is shared.
   * It has no Bijie counterpart, since Bijie has no NIR band.
5. **Inputs differ between ours and the L4S baselines.**
   * UNet sees SWIR (B11, B12) and B8A, and DeepLabV3 sees NIR, while our model sees NDVI but no SWIR.
   * The baseline tables carry an Input column so that a reader can see that the L4S comparison is not input-matched.
6. **The flow-matching group needs its own inference-mode table per set** (B-P.4, L-P.5).
   * In `aux` mode the velocity branch acts only through training, so `no_vsmooth` and `fm_loss_off` should equal `full`.
   * Their effect, if any, is visible only in the `released` / `inverse` flow modes.
7. **The image-level rule means a different ground area on each dataset.**
   * ≥ 20 predicted pixels is about 500 m² on L4S (5 m effective pixels after the 128 → 256 upsampling) and about 20 m² on Sikkim (about 1.06 m pixels).
   * Image-level numbers are therefore compared only within a dataset, never across.
8. **Sikkim's DEM is different in kind, not just in source.**
   * Copernicus GLO-30 resampled to about 1 m means one DEM cell covers about 28 × 28 pixels. The internal Sobel slope and the geomorphological term see piecewise-flat terrain inside each cell.
   * Rows that depend on fine-scale slope (`no_dem_slope`, `no_geo`) may therefore behave differently on Sikkim than in-domain, including a *gain* for `no_dem_slope`.
   * B-P.8 states this per row.
9. **The pilot is a separate regime with early stopping** (patience 10, 40 epochs).
   * Its Best Epoch column is not comparable with the paper regime's.
   * Its sets exist only to show whether the ablation conclusions survive a change of training budget.

### 18.2 Bijie, paper regime: complete ablation set (B-P)

Training: paper regime (manuscript settings: AdamW 3e-4, batch 8, FP32, ReduceLROnPlateau, clip 1.0; Bijie 150 / L4S 200 epochs, no early stop). Evaluation: pooled pixel metrics, checkpoint and threshold chosen on the 554 validation images, threshold frozen, `aux` inference unless the table says otherwise. Every Δ is against the `full` row **of this table** (same dataset, same regime); it is never compared across regimes or datasets. Size class (section 17.1): large / small / no change.

#### Table B-P.1 Training and model selection on validation (554 validation images)

| Group | Variant | What is removed or changed | Params (M) | Seeds | Best Epoch | Epochs run | Threshold | Val Accuracy ↑ | Val Precision ↑ | Val Recall ↑ | Val F1 ↑ | Val IoU ↑ | Val F1, manuscript metric (thr 0.6) | Train time (h) |
|:--|:--|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | nothing | 5.937 | 3 |  |  |  |  |  |  |  |  |  |  |
| A. Streams | w/o RGB encoder | optical encoder removed | 4.563 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | terrain encoder (+ internal slope) removed | 4.566 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | context encoder removed | 4.561 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | DEM and context encoders removed | 3.139 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | RGB and DEM encoders removed | 3.141 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | DEM + slope zeroed in every stream | 5.937 | 3 |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | gated fusion -> average | 5.813 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | gated fusion -> concat + 1x1 conv | 5.910 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | spatial gamma removed | 5.825 | 1† |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | velocity UNet + FM losses removed | 4.157 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | velocity UNet kept, FM + smoothness weights 0 | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | lambda_geo = 0 | 5.937 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | lambda_v = 0 | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | Tversky -> BCE + Dice | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | alpha = beta = 0.5 | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | pyramid width 48 -> 24 | 2.756 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 | pyramid width 48 -> 64 | 9.199 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel | internal Sobel slope removed from DEM encoder | 5.934 | 1† |  |  |  |  |  |  |  |  |  |  |

#### Table B-P.2 Bijie held-out test (278 images: 77 landslide, 201 non-landslide): pixel metrics

| Group | Variant | What is removed or changed | Params (M) | Seeds | Best Epoch | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | F1 per landslide image ↑ | ΔF1 | ΔIoU | ΔPrecision | ΔRecall | Size class |
|:--|:--|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | nothing | 5.937 | 3 |  |  |  |  |  |  |  |  | — | — | — | — |  |
| A. Streams | w/o RGB encoder | optical encoder removed | 4.563 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | terrain encoder (+ internal slope) removed | 4.566 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | context encoder removed | 4.561 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | DEM and context encoders removed | 3.139 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | RGB and DEM encoders removed | 3.141 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | DEM + slope zeroed in every stream | 5.937 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | gated fusion -> average | 5.813 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | gated fusion -> concat + 1x1 conv | 5.910 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | spatial gamma removed | 5.825 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | velocity UNet + FM losses removed | 4.157 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | velocity UNet kept, FM + smoothness weights 0 | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | lambda_geo = 0 | 5.937 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | lambda_v = 0 | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | Tversky -> BCE + Dice | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | alpha = beta = 0.5 | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | pyramid width 48 -> 24 | 2.756 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 | pyramid width 48 -> 64 | 9.199 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel | internal Sobel slope removed from DEM encoder | 5.934 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |

#### Table B-P.3 Image-level landslide presence detection (≥ 20 predicted pixels = flagged)

| Group | Variant | Seeds | Bijie test: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | ΔSens | ΔSpec | ΔAUROC |
|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | 3 |  |  |  |  | — | — | — |
| A. Streams | w/o RGB encoder | 3 |  |  |  |  |  |  |  |
|  | w/o DEM encoder | 3 |  |  |  |  |  |  |  |
|  | w/o context encoder | 3 |  |  |  |  |  |  |  |
|  | RGB encoder only | 1† |  |  |  |  |  |  |  |
|  | Context encoder only | 1† |  |  |  |  |  |  |  |
|  | No topography (information) | 3 |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | 3 |  |  |  |  |  |  |  |
|  | Concat fusion | 3 |  |  |  |  |  |  |  |
|  | Channel-gate fusion | 1† |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | 3 |  |  |  |  |  |  |  |
|  | CFM loss off | 1† |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | 3 |  |  |  |  |  |  |  |
|  | No velocity smoothness | 1† |  |  |  |  |  |  |  |
|  | BCE + Dice | 1† |  |  |  |  |  |  |  |
|  | Symmetric Tversky | 1† |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | 1† |  |  |  |  |  |  |  |
|  | Width 64 | 1† |  |  |  |  |  |  |  |
|  | No slope channel | 1† |  |  |  |  |  |  |  |

#### Table B-P.4 Flow-matching group under every inference mode

Only rows that have a velocity branch can be run in the flow modes; `aux_only` has none and is shown in `aux` mode only. This is where `no_vsmooth` and `fm_loss_off` can differ from `full`: in `aux` mode they are expected to match it.

| Variant | Seeds | Bijie test: F1 aux ↑ | F1 released ↑ | F1 inverse ↑ | Noise sd (flow) | Sikkim (all): F1 aux ↑ | F1 released ↑ | F1 inverse ↑ | Noise sd (flow) |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Full TriEncoderCFMNet** | 3 |  |  |  |  |  |  |  |  |
| No CFM branch | 3 |  | n/a | n/a | n/a |  | n/a | n/a | n/a |
| CFM loss off | 1† |  |  |  |  |  |  |  |  |
| No velocity smoothness | 1† |  |  |  |  |  |  |  |  |

#### Table B-P.5 Sikkim zero-shot, Bijie-trained checkpoints of this regime, threshold frozen from Bijie validation: all 714 chips (238 landslide, 476 non-landslide)

| Group | Variant | Seeds | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | Transfer ratio (Sikkim F1 / Bijie test F1) ↑ | ΔF1 | ΔTransfer ratio | Rank on Bijie test | Rank on Sikkim |
|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | 3 |  |  |  |  |  |  |  | — | — |  |  |
| A. Streams | w/o RGB encoder | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | 1† |  |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | 1† |  |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | 3 |  |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | 1† |  |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | 1† |  |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | 1† |  |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | 1† |  |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | 1† |  |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | 1† |  |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 | 1† |  |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel | 1† |  |  |  |  |  |  |  |  |  |  |  |

#### Table B-P.6 Sikkim subsets: label quality and outline quality

| Group | Variant | QC subset (532): Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 QC − F1 all | Positives only (238): F1 ↑ | QC positives only (56): F1 ↑ | ΔF1 (QC subset) |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** |  |  |  |  |  |  |  |  | — |
| A. Streams | w/o RGB encoder |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only |  |  |  |  |  |  |  |  |  |
|  | Context encoder only |  |  |  |  |  |  |  |  |  |
|  | No topography (information) |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion |  |  |  |  |  |  |  |  |  |
|  | Concat fusion |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch |  |  |  |  |  |  |  |  |  |
|  | CFM loss off |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 |  |  |  |  |  |  |  |  |  |
|  | Width 64 |  |  |  |  |  |  |  |  |  |
|  | No slope channel |  |  |  |  |  |  |  |  |  |

#### Table B-P.7 Sikkim image-level detection and robustness

| Group | Variant | Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | F1 DEM on ↑ | F1 DEM off ↑ | ΔF1 (off − on) | AUROC DEM off ↑ | Frozen threshold | Oracle threshold | F1 oracle (upper bound) | Calibration gap (oracle − frozen) |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** |  |  |  |  |  |  | — |  |  |  |  |  |
| A. Streams | w/o RGB encoder |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder |  |  |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) |  |  |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion |  |  |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch |  |  |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off |  |  |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness |  |  |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky |  |  |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel |  |  |  |  |  |  |  |  |  |  |  |  |

DEM off: the DEM stream and the DEM channel of the context are zeroed at test time (the slope is computed from the zeroed DEM, so it is zero too). For `info_no_topo` the DEM-off F1 must equal the DEM-on F1; any difference is a bug.

Coverage today: seed 0 of 12 variants is evaluated (`crossregion_sikkim_paper_seed0.json`). `full` follows automatically after its three Bijie seeds; seeds 1-2 of the core variants and the six extra variants still need an `eval_crossregion.py --tag paper` run once they are trained (section 18.1, item 2).

#### Table B-P.8 What each row must show on Bijie (no numbers)

| Variant | Information still available on Bijie | F1 / IoU | Precision | Recall | Image level | Why (logic of the model on this dataset) | Sikkim (Bijie-trained) | Why on Sikkim |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| **Full TriEncoderCFMNet** | RGB, DEM, internal slope (context = RGB ‖ DEM, i.e. a copy of the other two streams) | reference | reference | reference | reference | 0.8 m TripleSat imagery: scar texture is fully resolved optically, so most signal is in RGB | reference; keeps the largest share of its Bijie F1 | reference |
| w/o RGB encoder | everything: RGB still enters through the context stream | small drop or no change | = or ↓ | = | Spec = or ↓ | no information is lost; tests only whether a *dedicated* optical encoder beats RGB mixed with DEM in the context encoder | small drop or no change | optical appearance changes most between the Bijie TripleSat scenes and the Esri Wayback mosaic; a dedicated optical encoder may overfit Bijie colours |
| w/o DEM encoder | RGB, DEM (through context); **no explicit slope anywhere** | small drop | ↓ (flat bare-ground false alarms) | = | Spec ↓ | DEM survives in the context, but the explicit slope is gone; on Bijie the slope is the only engineered terrain feature | drop if terrain transfers | the Copernicus GLO-30 DEM is 30 m resampled to ~1 m, so the internal slope is near-constant inside each 30 m cell; terrain still helps only at hillslope scale |
| w/o context encoder | everything: the context stream on Bijie is only RGB ‖ DEM | no change expected | = | = | = | Bijie's context stream is RGB ‖ DEM, a copy of the two other inputs; a drop here would mean the third encoder helps through capacity or early fusion, not through information | no change expected (redundant on Bijie) | same reasoning as in-domain |
| RGB encoder only | RGB only | drop (size class decides the multimodal claim on Bijie) | ↓ | = or ↓ | Spec ↓, AUROC ↓ | at 0.8 m RGB alone is strong; if the drop is small, the paper must say that on Bijie the topography adds little | **largest drop**; lowest transfer ratio | nothing but appearance to transfer |
| Context encoder only | RGB + DEM, early-fused in one encoder; no explicit slope | small drop | = | ↓ | = | same information as full, one early-fusion encoder; isolates the value of separate encoders | drop | early fusion of RGB and a differently sourced DEM |
| No topography (information) | RGB only, still through three encoders (architecture unchanged) | drop ≥ w/o DEM encoder | ↓ | ↓ | Spec ↓ | the cleanest test of the geology-aware claim on Bijie: architecture intact, terrain removed | **large drop**; DEM-off = DEM-on (sanity check) | if terrain is the transferable cue, this is where it shows |
| Mean fusion | everything (architecture / loss change only) | drop | ↓ | = | AUROC ↓ | on Bijie two streams are copies inside the context, so learned down-weighting of redundancy should matter | **large drop** | gating should down-weight the shifted DEM stream; averaging cannot |
| Concat fusion | everything (architecture / loss change only) | small drop | ↓ | = | = | learned linear mix versus gating | drop | a fixed linear mix learned on Bijie cannot adapt per scene |
| Channel-gate fusion | everything (architecture / loss change only) | small drop or no change | = | ↓ at edges | = | per-pixel gamma at 0.8 m resolves scar edges | small drop | per-scene weights kept, per-pixel gamma lost |
| No CFM branch | everything (architecture / loss change only) | drop if CFM is a contribution | = | ↓ | = | the pilot showed no drop; the paper regime decides | drop if CFM is a contribution | the pilot showed aux_only ≥ full on Sikkim |
| CFM loss off | everything (architecture / loss change only) | ≈ No CFM branch | = | ↓ | = | separates FM supervision from the extra parameters | ≈ No CFM branch | - |
| No geomorphological term | everything (architecture / loss change only) | small drop | **↓** (signature) | = or ↑ | Spec ↓ | the prior penalises mask edges where the DEM is flat; 201 of 278 Bijie test images are landslide-free, so false alarms dominate errors | **drop larger than in-domain** | a physical prior should help most where appearance changes; the GLO-30 gradients are coarse, so a smaller effect is possible and must be reported as such |
| No velocity smoothness | everything (architecture / loss change only) | no change (aux mode) | = | = | = | acts only on the flow field; see the CFM-modes table | no change | - |
| BCE + Dice | everything (architecture / loss change only) | no change or small drop | ↓ | ↑ | Spec ↓ | the FP-penalising Tversky should buy precision | no change; recall ↑, specificity ↓ | - |
| Symmetric Tversky | everything (architecture / loss change only) | no change | ↓ | ↑ | = | same reading as BCE + Dice | no change | - |
| Width 24 | everything (architecture / loss change only) | small drop | = | ↓ | = | 1,941 training images: capacity may matter | small drop or no change | smaller models sometimes transfer better |
| Width 64 | everything (architecture / loss change only) | no change or drop | = | = | = | more capacity on a small dataset risks overfitting | no change or drop | overfits Bijie appearance |
| No slope channel | RGB, DEM; no explicit slope anywhere | small drop | ↓ | ↓ on steep scarps | = | on Bijie the internal Sobel slope is the only explicit slope, so this row really removes it | no change or **gain** | the internal Sobel slope of a resampled 30 m DEM is a blocky, low-information channel on Sikkim |

### 18.3 Bijie, pilot regime: complete ablation set (B-R)

Training: pilot regime (AdamW 3e-4, batch 32, FP16, 40 epochs, early stop patience 10; supplementary only). Evaluation: pooled pixel metrics, checkpoint and threshold chosen on the 554 validation images, threshold frozen, `aux` inference unless the table says otherwise. Every Δ is against the `full` row **of this table** (same dataset, same regime); it is never compared across regimes or datasets. Size class (section 17.1): large / small / no change.
The pilot rows are kept so the reader can see that the ablation conclusions do (or do not) survive a change of training budget. They are never mixed with paper-regime rows in one table.

#### Table B-R.1 Training and model selection on validation (554 validation images)

| Group | Variant | What is removed or changed | Params (M) | Seeds | Best Epoch | Epochs run | Threshold | Val Accuracy ↑ | Val Precision ↑ | Val Recall ↑ | Val F1 ↑ | Val IoU ↑ | Val F1, manuscript metric (thr 0.6) | Train time (h) |
|:--|:--|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | nothing | 5.937 | 3 |  |  |  |  |  |  |  |  |  |  |
| A. Streams | w/o RGB encoder | optical encoder removed | 4.563 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | terrain encoder (+ internal slope) removed | 4.566 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | context encoder removed | 4.561 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | DEM and context encoders removed | 3.139 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | RGB and DEM encoders removed | 3.141 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | DEM + slope zeroed in every stream | 5.937 | 3 |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | gated fusion -> average | 5.813 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | gated fusion -> concat + 1x1 conv | 5.910 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | spatial gamma removed | 5.825 | 1† |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | velocity UNet + FM losses removed | 4.157 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | velocity UNet kept, FM + smoothness weights 0 | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | lambda_geo = 0 | 5.937 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | lambda_v = 0 | 5.937 | 0 (not run) |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | Tversky -> BCE + Dice | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | alpha = beta = 0.5 | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | pyramid width 48 -> 24 | 2.756 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 | pyramid width 48 -> 64 | 9.199 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel | internal Sobel slope removed from DEM encoder | 5.934 | 1† |  |  |  |  |  |  |  |  |  |  |

The manuscript-metric column is empty for the pilot: the pilot script did not log it.

#### Table B-R.2 Bijie held-out test (278 images: 77 landslide, 201 non-landslide): pixel metrics

| Group | Variant | What is removed or changed | Params (M) | Seeds | Best Epoch | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | F1 per landslide image ↑ | ΔF1 | ΔIoU | ΔPrecision | ΔRecall | Size class |
|:--|:--|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | nothing | 5.937 | 3 |  |  |  |  |  |  |  |  | — | — | — | — |  |
| A. Streams | w/o RGB encoder | optical encoder removed | 4.563 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | terrain encoder (+ internal slope) removed | 4.566 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | context encoder removed | 4.561 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | DEM and context encoders removed | 3.139 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | RGB and DEM encoders removed | 3.141 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | DEM + slope zeroed in every stream | 5.937 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | gated fusion -> average | 5.813 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | gated fusion -> concat + 1x1 conv | 5.910 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | spatial gamma removed | 5.825 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | velocity UNet + FM losses removed | 4.157 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | velocity UNet kept, FM + smoothness weights 0 | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | lambda_geo = 0 | 5.937 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | lambda_v = 0 | 5.937 | 0 (not run) |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | Tversky -> BCE + Dice | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | alpha = beta = 0.5 | 5.937 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | pyramid width 48 -> 24 | 2.756 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 | pyramid width 48 -> 64 | 9.199 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel | internal Sobel slope removed from DEM encoder | 5.934 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |

#### Table B-R.3 Image-level landslide presence detection (≥ 20 predicted pixels = flagged)

| Group | Variant | Seeds | Bijie test: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | ΔSens | ΔSpec | ΔAUROC |
|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | 3 |  |  |  |  | — | — | — |
| A. Streams | w/o RGB encoder | 3 |  |  |  |  |  |  |  |
|  | w/o DEM encoder | 3 |  |  |  |  |  |  |  |
|  | w/o context encoder | 3 |  |  |  |  |  |  |  |
|  | RGB encoder only | 1† |  |  |  |  |  |  |  |
|  | Context encoder only | 1† |  |  |  |  |  |  |  |
|  | No topography (information) | 3 |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | 3 |  |  |  |  |  |  |  |
|  | Concat fusion | 3 |  |  |  |  |  |  |  |
|  | Channel-gate fusion | 1† |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | 3 |  |  |  |  |  |  |  |
|  | CFM loss off | 1† |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | 3 |  |  |  |  |  |  |  |
|  | No velocity smoothness | 0 (not run) |  |  |  |  |  |  |  |
|  | BCE + Dice | 1† |  |  |  |  |  |  |  |
|  | Symmetric Tversky | 1† |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | 1† |  |  |  |  |  |  |  |
|  | Width 64 | 1† |  |  |  |  |  |  |  |
|  | No slope channel | 1† |  |  |  |  |  |  |  |

#### Table B-R.4 Flow-matching group under every inference mode

Only rows that have a velocity branch can be run in the flow modes; `aux_only` has none and is shown in `aux` mode only. This is where `no_vsmooth` and `fm_loss_off` can differ from `full`: in `aux` mode they are expected to match it.

| Variant | Seeds | Bijie test: F1 aux ↑ | F1 released ↑ | F1 inverse ↑ | Noise sd (flow) | Sikkim (all): F1 aux ↑ | F1 released ↑ | F1 inverse ↑ | Noise sd (flow) |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Full TriEncoderCFMNet** | 3 |  |  |  |  |  |  |  |  |
| No CFM branch | 3 |  | n/a | n/a | n/a |  | n/a | n/a | n/a |
| CFM loss off | 1† |  |  |  |  |  |  |  |  |
| No velocity smoothness | 0 (not run) |  |  |  |  |  |  |  |  |

#### Table B-R.5 Sikkim zero-shot, Bijie-trained checkpoints of this regime, threshold frozen from Bijie validation: all 714 chips (238 landslide, 476 non-landslide)

| Group | Variant | Seeds | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | Transfer ratio (Sikkim F1 / Bijie test F1) ↑ | ΔF1 | ΔTransfer ratio | Rank on Bijie test | Rank on Sikkim |
|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | 3 |  |  |  |  |  |  |  | — | — |  |  |
| A. Streams | w/o RGB encoder | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | 1† |  |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | 1† |  |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | 3 |  |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | 1† |  |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | 1† |  |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | 3 |  |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | 0 (not run) |  |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | 1† |  |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | 1† |  |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | 1† |  |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 | 1† |  |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel | 1† |  |  |  |  |  |  |  |  |  |  |  |

#### Table B-R.6 Sikkim subsets: label quality and outline quality

| Group | Variant | QC subset (532): Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 QC − F1 all | Positives only (238): F1 ↑ | QC positives only (56): F1 ↑ | ΔF1 (QC subset) |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** |  |  |  |  |  |  |  |  | — |
| A. Streams | w/o RGB encoder |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only |  |  |  |  |  |  |  |  |  |
|  | Context encoder only |  |  |  |  |  |  |  |  |  |
|  | No topography (information) |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion |  |  |  |  |  |  |  |  |  |
|  | Concat fusion |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch |  |  |  |  |  |  |  |  |  |
|  | CFM loss off |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 |  |  |  |  |  |  |  |  |  |
|  | Width 64 |  |  |  |  |  |  |  |  |  |
|  | No slope channel |  |  |  |  |  |  |  |  |  |

#### Table B-R.7 Sikkim image-level detection and robustness

| Group | Variant | Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | F1 DEM on ↑ | F1 DEM off ↑ | ΔF1 (off − on) | AUROC DEM off ↑ | Frozen threshold | Oracle threshold | F1 oracle (upper bound) | Calibration gap (oracle − frozen) |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** |  |  |  |  |  |  | — |  |  |  |  |  |
| A. Streams | w/o RGB encoder |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder |  |  |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) |  |  |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion |  |  |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch |  |  |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off |  |  |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness |  |  |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky |  |  |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel |  |  |  |  |  |  |  |  |  |  |  |  |

DEM off: the DEM stream and the DEM channel of the context are zeroed at test time (the slope is computed from the zeroed DEM, so it is zero too). For `info_no_topo` the DEM-off F1 must equal the DEM-on F1; any difference is a bug.

Coverage today: the 9 core variants × 3 seeds (`crossregion_sikkim_3seed.json`) and seed 0 of `rgb_only` (`crossregion_sikkim_seed0.json`); the other extras were not evaluated in the pilot.

#### Table B-R.8 What each row must show on Bijie (no numbers)

| Variant | Information still available on Bijie | F1 / IoU | Precision | Recall | Image level | Why (logic of the model on this dataset) | Sikkim (Bijie-trained) | Why on Sikkim |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| **Full TriEncoderCFMNet** | RGB, DEM, internal slope (context = RGB ‖ DEM, i.e. a copy of the other two streams) | reference | reference | reference | reference | 0.8 m TripleSat imagery: scar texture is fully resolved optically, so most signal is in RGB | reference; keeps the largest share of its Bijie F1 | reference |
| w/o RGB encoder | everything: RGB still enters through the context stream | small drop or no change | = or ↓ | = | Spec = or ↓ | no information is lost; tests only whether a *dedicated* optical encoder beats RGB mixed with DEM in the context encoder | small drop or no change | optical appearance changes most between the Bijie TripleSat scenes and the Esri Wayback mosaic; a dedicated optical encoder may overfit Bijie colours |
| w/o DEM encoder | RGB, DEM (through context); **no explicit slope anywhere** | small drop | ↓ (flat bare-ground false alarms) | = | Spec ↓ | DEM survives in the context, but the explicit slope is gone; on Bijie the slope is the only engineered terrain feature | drop if terrain transfers | the Copernicus GLO-30 DEM is 30 m resampled to ~1 m, so the internal slope is near-constant inside each 30 m cell; terrain still helps only at hillslope scale |
| w/o context encoder | everything: the context stream on Bijie is only RGB ‖ DEM | no change expected | = | = | = | Bijie's context stream is RGB ‖ DEM, a copy of the two other inputs; a drop here would mean the third encoder helps through capacity or early fusion, not through information | no change expected (redundant on Bijie) | same reasoning as in-domain |
| RGB encoder only | RGB only | drop (size class decides the multimodal claim on Bijie) | ↓ | = or ↓ | Spec ↓, AUROC ↓ | at 0.8 m RGB alone is strong; if the drop is small, the paper must say that on Bijie the topography adds little | **largest drop**; lowest transfer ratio | nothing but appearance to transfer |
| Context encoder only | RGB + DEM, early-fused in one encoder; no explicit slope | small drop | = | ↓ | = | same information as full, one early-fusion encoder; isolates the value of separate encoders | drop | early fusion of RGB and a differently sourced DEM |
| No topography (information) | RGB only, still through three encoders (architecture unchanged) | drop ≥ w/o DEM encoder | ↓ | ↓ | Spec ↓ | the cleanest test of the geology-aware claim on Bijie: architecture intact, terrain removed | **large drop**; DEM-off = DEM-on (sanity check) | if terrain is the transferable cue, this is where it shows |
| Mean fusion | everything (architecture / loss change only) | drop | ↓ | = | AUROC ↓ | on Bijie two streams are copies inside the context, so learned down-weighting of redundancy should matter | **large drop** | gating should down-weight the shifted DEM stream; averaging cannot |
| Concat fusion | everything (architecture / loss change only) | small drop | ↓ | = | = | learned linear mix versus gating | drop | a fixed linear mix learned on Bijie cannot adapt per scene |
| Channel-gate fusion | everything (architecture / loss change only) | small drop or no change | = | ↓ at edges | = | per-pixel gamma at 0.8 m resolves scar edges | small drop | per-scene weights kept, per-pixel gamma lost |
| No CFM branch | everything (architecture / loss change only) | drop if CFM is a contribution | = | ↓ | = | the pilot showed no drop; the paper regime decides | drop if CFM is a contribution | the pilot showed aux_only ≥ full on Sikkim |
| CFM loss off | everything (architecture / loss change only) | ≈ No CFM branch | = | ↓ | = | separates FM supervision from the extra parameters | ≈ No CFM branch | - |
| No geomorphological term | everything (architecture / loss change only) | small drop | **↓** (signature) | = or ↑ | Spec ↓ | the prior penalises mask edges where the DEM is flat; 201 of 278 Bijie test images are landslide-free, so false alarms dominate errors | **drop larger than in-domain** | a physical prior should help most where appearance changes; the GLO-30 gradients are coarse, so a smaller effect is possible and must be reported as such |
| No velocity smoothness | everything (architecture / loss change only) | no change (aux mode) | = | = | = | acts only on the flow field; see the CFM-modes table | no change | - |
| BCE + Dice | everything (architecture / loss change only) | no change or small drop | ↓ | ↑ | Spec ↓ | the FP-penalising Tversky should buy precision | no change; recall ↑, specificity ↓ | - |
| Symmetric Tversky | everything (architecture / loss change only) | no change | ↓ | ↑ | = | same reading as BCE + Dice | no change | - |
| Width 24 | everything (architecture / loss change only) | small drop | = | ↓ | = | 1,941 training images: capacity may matter | small drop or no change | smaller models sometimes transfer better |
| Width 64 | everything (architecture / loss change only) | no change or drop | = | = | = | more capacity on a small dataset risks overfitting | no change or drop | overfits Bijie appearance |
| No slope channel | RGB, DEM; no explicit slope anywhere | small drop | ↓ | ↓ on steep scarps | = | on Bijie the internal Sobel slope is the only explicit slope, so this row really removes it | no change or **gain** | the internal Sobel slope of a resampled 30 m DEM is a blocky, low-information channel on Sikkim |

### 18.4 Landslide4Sense, paper regime: complete ablation set (L-P)

Training: paper regime (manuscript settings: AdamW 3e-4, batch 8, FP32, ReduceLROnPlateau, clip 1.0; Bijie 150 / L4S 200 epochs, no early stop). Evaluation: pooled pixel metrics, checkpoint and threshold chosen on the 760 validation patches, threshold frozen, `aux` inference unless the table says otherwise. Every Δ is against the `full` row **of this table** (same dataset, same regime); it is never compared across regimes or datasets. Size class (section 17.1): large / small / no change.
The row marked *proposed* is not yet trained (section 18.1, item 4).

#### Table L-P.1 Training and model selection on validation (760 validation patches)

| Group | Variant | What is removed or changed | Params (M) | Seeds | Best Epoch | Epochs run | Threshold | Val Accuracy ↑ | Val Precision ↑ | Val Recall ↑ | Val F1 ↑ | Val IoU ↑ | Val F1, manuscript metric (thr 0.6) | Train time (h) |
|:--|:--|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | nothing | 5.942 | 1 → **3 required** |  |  |  |  |  |  |  |  |  |  |
| A. Streams | w/o RGB encoder | optical encoder removed | 4.568 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | terrain encoder (+ internal slope) removed | 4.570 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | context encoder removed | 4.561 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | DEM and context encoders removed | 3.139 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | RGB and DEM encoders removed | 3.146 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | DEM + slope zeroed in every stream | 5.942 | 3 |  |  |  |  |  |  |  |  |  |  |
| A. Streams (proposed, L4S only) | No NDVI (information) *proposed* | NDVI channel of the context stack zeroed; nothing else changes | 5.942 | 0 (3 if run) |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | gated fusion -> average | 5.818 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | gated fusion -> concat + 1x1 conv | 5.915 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | spatial gamma removed | 5.830 | 1† |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | velocity UNet + FM losses removed | 4.161 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | velocity UNet kept, FM + smoothness weights 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | lambda_geo = 0 | 5.942 | 3 |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | lambda_v = 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | Tversky -> BCE + Dice | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | alpha = beta = 0.5 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | pyramid width 48 -> 24 | 2.759 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 | pyramid width 48 -> 64 | 9.205 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel | internal Sobel slope removed from DEM encoder | 5.939 | 1† |  |  |  |  |  |  |  |  |  |  |

#### Table L-P.2 L4S held-out split test (379 patches: 223 landslide, 156 non-landslide): pixel metrics

| Group | Variant | What is removed or changed | Params (M) | Seeds | Best Epoch | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | F1 per landslide image ↑ | ΔF1 | ΔIoU | ΔPrecision | ΔRecall | Size class |
|:--|:--|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | nothing | 5.942 | 1 → **3 required** |  |  |  |  |  |  |  |  | — | — | — | — |  |
| A. Streams | w/o RGB encoder | optical encoder removed | 4.568 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | terrain encoder (+ internal slope) removed | 4.570 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | context encoder removed | 4.561 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | DEM and context encoders removed | 3.139 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | RGB and DEM encoders removed | 3.146 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | DEM + slope zeroed in every stream | 5.942 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
| A. Streams (proposed, L4S only) | No NDVI (information) *proposed* | NDVI channel of the context stack zeroed; nothing else changes | 5.942 | 0 (3 if run) |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | gated fusion -> average | 5.818 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | gated fusion -> concat + 1x1 conv | 5.915 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | spatial gamma removed | 5.830 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | velocity UNet + FM losses removed | 4.161 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | velocity UNet kept, FM + smoothness weights 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | lambda_geo = 0 | 5.942 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | lambda_v = 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | Tversky -> BCE + Dice | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | alpha = beta = 0.5 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | pyramid width 48 -> 24 | 2.759 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 | pyramid width 48 -> 64 | 9.205 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel | internal Sobel slope removed from DEM encoder | 5.939 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |

#### Table L-P.3 L4S official test (800 patches: 536 landslide, 264 non-landslide; never used for a choice): pixel metrics

| Group | Variant | What is removed or changed | Params (M) | Seeds | Best Epoch | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | F1 per landslide image ↑ | F1 official − F1 split | ΔF1 | ΔIoU | ΔPrecision | ΔRecall | Size class |
|:--|:--|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | nothing | 5.942 | 1 → **3 required** |  |  |  |  |  |  |  |  |  | — | — | — | — |  |
| A. Streams | w/o RGB encoder | optical encoder removed | 4.568 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | terrain encoder (+ internal slope) removed | 4.570 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | context encoder removed | 4.561 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | DEM and context encoders removed | 3.139 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | RGB and DEM encoders removed | 3.146 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | DEM + slope zeroed in every stream | 5.942 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| A. Streams (proposed, L4S only) | No NDVI (information) *proposed* | NDVI channel of the context stack zeroed; nothing else changes | 5.942 | 0 (3 if run) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | gated fusion -> average | 5.818 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | gated fusion -> concat + 1x1 conv | 5.915 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | spatial gamma removed | 5.830 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | velocity UNet + FM losses removed | 4.161 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | velocity UNet kept, FM + smoothness weights 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | lambda_geo = 0 | 5.942 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | lambda_v = 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | Tversky -> BCE + Dice | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | alpha = beta = 0.5 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | pyramid width 48 -> 24 | 2.759 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 | pyramid width 48 -> 64 | 9.205 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel | internal Sobel slope removed from DEM encoder | 5.939 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

#### Table L-P.4 Image-level landslide presence detection (≥ 20 predicted pixels = flagged)

| Group | Variant | Seeds | Split test: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | Official test: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | ΔAUROC (official) |
|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | 1 → **3 required** |  |  |  |  |  |  |  |  | — |
| A. Streams | w/o RGB encoder | 3 |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | 3 |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | 3 |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | 1† |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | 1† |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | 3 |  |  |  |  |  |  |  |  |  |
| A. Streams (proposed, L4S only) | No NDVI (information) *proposed* | 0 (3 if run) |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | 3 |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | 3 |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | 1† |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | 3 |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | 1† |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | 3 |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | 1† |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | 1† |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | 1† |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | 1† |  |  |  |  |  |  |  |  |  |
|  | Width 64 | 1† |  |  |  |  |  |  |  |  |  |
|  | No slope channel | 1† |  |  |  |  |  |  |  |  |  |

#### Table L-P.5 Flow-matching group under every inference mode

Only rows that have a velocity branch can be run in the flow modes; `aux_only` has none and is shown in `aux` mode only. This is where `no_vsmooth` and `fm_loss_off` can differ from `full`: in `aux` mode they are expected to match it.

| Variant | Seeds | Split test: F1 aux ↑ | F1 released ↑ | F1 inverse ↑ | Noise sd (flow) | Official test: F1 aux ↑ | F1 released ↑ | F1 inverse ↑ | Noise sd (flow) |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Full TriEncoderCFMNet** | 1 → **3 required** |  |  |  |  |  |  |  |  |
| No CFM branch | 3 |  | n/a | n/a | n/a |  | n/a | n/a | n/a |
| CFM loss off | 1† |  |  |  |  |  |  |  |  |
| No velocity smoothness | 1† |  |  |  |  |  |  |  |  |

#### Table L-P.6 What each row must show on Landslide4Sense (no numbers)

| Variant | Information still available on L4S | F1 / IoU | Precision | Recall | Image level | Why (logic of the model on this dataset) |
|:--|:--|:--|:--|:--|:--|:--|
| **Full TriEncoderCFMNet** | RGB, DEM, internal slope, NDVI, B13 slope (context = R, G, B, NDVI, B13, B14) | reference | reference | reference | reference | 10 m Sentinel-2 (upsampled 128 → 256): a scar is a few pixels wide, so spectral (NDVI) and terrain cues matter more than texture |
| w/o RGB encoder | everything: RGB still enters through the context stream | no change or small drop | = | = | = | no information is lost (RGB is in the context); at 10 m the optical texture adds little |
| w/o DEM encoder | everything: DEM (B14) and slope (B13) still enter through the context; only the internal Sobel slope is lost | no change or small drop | = | = or ↓ | = | DEM and slope still reach the model through B13 and B14 in the context; only the internal Sobel slope is lost |
| w/o context encoder | RGB, DEM, internal slope; **NDVI and B13 are lost** (NDVI exists only in the context stream) | **large drop** (the decisive L4S stream row) | ↓ | **↓** (vegetation loss is the main scar cue at 10 m) | Sens ↓ | NDVI exists only in the context stream, so this row removes NDVI and B13 together |
| RGB encoder only | RGB only | **largest drop** | ↓↓ | ↓↓ | Sens ↓, AUROC ↓ | 3 visible bands at 10 m are the weakest input in the study |
| Context encoder only | RGB, NDVI, B13 slope, DEM, early-fused in one encoder (almost all information) | small drop or no change | = | = | ≈ full | the context encoder alone sees almost all information; a near-full score means the separate encoders matter only on Bijie |
| No topography (information) | RGB + NDVI (DEM stream zeroed, context B13 and B14 zeroed) | drop | ↓ (flat-terrain false alarms) | ↓ | Spec ↓ | terrain removed but NDVI kept; compare with No NDVI to rank the two kinds of information |
| No NDVI (information) *proposed* | RGB, DEM, both slopes; NDVI lost | drop (proposed) | ↓ | ↓ | Sens ↓ | the only row that separates NDVI from slope/DEM inside the context; without it a drop in 'w/o context encoder' cannot be attributed |
| Mean fusion | everything (architecture / loss change only) | small drop | ↓ | = | AUROC ↓ | streams carry less duplicated information on L4S than on Bijie |
| Concat fusion | everything (architecture / loss change only) | small drop or no change | = | = | = | learned linear mix versus gating |
| Channel-gate fusion | everything (architecture / loss change only) | no change | = | = | = | a per-pixel gamma has little to resolve when a scar spans a few upsampled pixels |
| No CFM branch | everything (architecture / loss change only) | drop if CFM is a contribution | = | ↓ | = | the pilot showed no drop; the paper regime decides |
| CFM loss off | everything (architecture / loss change only) | ≈ No CFM branch | = | ↓ | = | separates FM supervision from the extra parameters |
| No geomorphological term | everything (architecture / loss change only) | small drop or no change | ↓ | = | Spec ↓ | the DEM gradient at 10 m (upsampled) is smooth, so the edge prior is weaker than on Bijie |
| No velocity smoothness | everything (architecture / loss change only) | no change (aux mode) | = | = | = | acts only on the flow field; see the CFM-modes table |
| BCE + Dice | everything (architecture / loss change only) | no change or small drop | ↓ | ↑ | Spec ↓ | the FP-penalising Tversky should buy precision |
| Symmetric Tversky | everything (architecture / loss change only) | no change | ↓ | ↑ | = | same reading as BCE + Dice |
| Width 24 | everything (architecture / loss change only) | small drop | = | ↓ | = | 2,660 training patches |
| Width 64 | everything (architecture / loss change only) | no change | = | = | = | saturation |
| No slope channel | everything: slope still enters as B13 in the context | no change | = | = | = | the slope still arrives as B13; a drop here would mean the internal Sobel slope differs usefully from B13 |

### 18.5 Landslide4Sense, pilot regime: complete ablation set (L-R)

Training: pilot regime (AdamW 3e-4, batch 32, FP16, 40 epochs, early stop patience 10; supplementary only). Evaluation: pooled pixel metrics, checkpoint and threshold chosen on the 760 validation patches, threshold frozen, `aux` inference unless the table says otherwise. Every Δ is against the `full` row **of this table** (same dataset, same regime); it is never compared across regimes or datasets. Size class (section 17.1): large / small / no change.
The pilot rows are kept so the reader can see that the ablation conclusions do (or do not) survive a change of training budget. They are never mixed with paper-regime rows in one table.

#### Table L-R.1 Training and model selection on validation (760 validation patches)

| Group | Variant | What is removed or changed | Params (M) | Seeds | Best Epoch | Epochs run | Threshold | Val Accuracy ↑ | Val Precision ↑ | Val Recall ↑ | Val F1 ↑ | Val IoU ↑ | Val F1, manuscript metric (thr 0.6) | Train time (h) |
|:--|:--|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | nothing | 5.942 | 2 |  |  |  |  |  |  |  |  |  |  |
| A. Streams | w/o RGB encoder | optical encoder removed | 4.568 | 2 |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | terrain encoder (+ internal slope) removed | 4.570 | 2 |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | context encoder removed | 4.561 | 2 |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | DEM and context encoders removed | 3.139 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | RGB and DEM encoders removed | 3.146 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | DEM + slope zeroed in every stream | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | gated fusion -> average | 5.818 | 1† (seed 1 unfinished) |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | gated fusion -> concat + 1x1 conv | 5.915 | 1† (seed 1 unfinished) |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | spatial gamma removed | 5.830 | 1† |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | velocity UNet + FM losses removed | 4.161 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | velocity UNet kept, FM + smoothness weights 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | lambda_geo = 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | lambda_v = 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | Tversky -> BCE + Dice | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | alpha = beta = 0.5 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | pyramid width 48 -> 24 | 2.759 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 | pyramid width 48 -> 64 | 9.205 | 1† |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel | internal Sobel slope removed from DEM encoder | 5.939 | 1† |  |  |  |  |  |  |  |  |  |  |

The manuscript-metric column is empty for the pilot: the pilot script did not log it.

#### Table L-R.2 L4S held-out split test (379 patches: 223 landslide, 156 non-landslide): pixel metrics

| Group | Variant | What is removed or changed | Params (M) | Seeds | Best Epoch | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | F1 per landslide image ↑ | ΔF1 | ΔIoU | ΔPrecision | ΔRecall | Size class |
|:--|:--|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | nothing | 5.942 | 2 |  |  |  |  |  |  |  |  | — | — | — | — |  |
| A. Streams | w/o RGB encoder | optical encoder removed | 4.568 | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | terrain encoder (+ internal slope) removed | 4.570 | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | context encoder removed | 4.561 | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | DEM and context encoders removed | 3.139 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | RGB and DEM encoders removed | 3.146 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | DEM + slope zeroed in every stream | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | gated fusion -> average | 5.818 | 1† (seed 1 unfinished) |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | gated fusion -> concat + 1x1 conv | 5.915 | 1† (seed 1 unfinished) |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | spatial gamma removed | 5.830 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | velocity UNet + FM losses removed | 4.161 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | velocity UNet kept, FM + smoothness weights 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | lambda_geo = 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | lambda_v = 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | Tversky -> BCE + Dice | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | alpha = beta = 0.5 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | pyramid width 48 -> 24 | 2.759 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 | pyramid width 48 -> 64 | 9.205 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel | internal Sobel slope removed from DEM encoder | 5.939 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |

#### Table L-R.3 L4S official test (800 patches: 536 landslide, 264 non-landslide; never used for a choice): pixel metrics

| Group | Variant | What is removed or changed | Params (M) | Seeds | Best Epoch | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | F1 per landslide image ↑ | F1 official − F1 split | ΔF1 | ΔIoU | ΔPrecision | ΔRecall | Size class |
|:--|:--|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | nothing | 5.942 | 2 |  |  |  |  |  |  |  |  |  | — | — | — | — |  |
| A. Streams | w/o RGB encoder | optical encoder removed | 4.568 | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | terrain encoder (+ internal slope) removed | 4.570 | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | context encoder removed | 4.561 | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | DEM and context encoders removed | 3.139 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | RGB and DEM encoders removed | 3.146 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | DEM + slope zeroed in every stream | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | gated fusion -> average | 5.818 | 1† (seed 1 unfinished) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | gated fusion -> concat + 1x1 conv | 5.915 | 1† (seed 1 unfinished) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | spatial gamma removed | 5.830 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | velocity UNet + FM losses removed | 4.161 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | velocity UNet kept, FM + smoothness weights 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | lambda_geo = 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | lambda_v = 0 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | Tversky -> BCE + Dice | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | alpha = beta = 0.5 | 5.942 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | pyramid width 48 -> 24 | 2.759 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | Width 64 | pyramid width 48 -> 64 | 9.205 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | No slope channel | internal Sobel slope removed from DEM encoder | 5.939 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

#### Table L-R.4 Image-level landslide presence detection (≥ 20 predicted pixels = flagged)

| Group | Variant | Seeds | Split test: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | Official test: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | ΔAUROC (official) |
|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| - | **Full TriEncoderCFMNet** | 2 |  |  |  |  |  |  |  |  | — |
| A. Streams | w/o RGB encoder | 2 |  |  |  |  |  |  |  |  |  |
|  | w/o DEM encoder | 2 |  |  |  |  |  |  |  |  |  |
|  | w/o context encoder | 2 |  |  |  |  |  |  |  |  |  |
|  | RGB encoder only | 1† |  |  |  |  |  |  |  |  |  |
|  | Context encoder only | 1† |  |  |  |  |  |  |  |  |  |
|  | No topography (information) | 1† |  |  |  |  |  |  |  |  |  |
| B. Fusion | Mean fusion | 1† (seed 1 unfinished) |  |  |  |  |  |  |  |  |  |
|  | Concat fusion | 1† (seed 1 unfinished) |  |  |  |  |  |  |  |  |  |
|  | Channel-gate fusion | 1† |  |  |  |  |  |  |  |  |  |
| C. Flow matching | No CFM branch | 1† |  |  |  |  |  |  |  |  |  |
|  | CFM loss off | 1† |  |  |  |  |  |  |  |  |  |
| D. Loss | No geomorphological term | 1† |  |  |  |  |  |  |  |  |  |
|  | No velocity smoothness | 1† |  |  |  |  |  |  |  |  |  |
|  | BCE + Dice | 1† |  |  |  |  |  |  |  |  |  |
|  | Symmetric Tversky | 1† |  |  |  |  |  |  |  |  |  |
| E. Capacity | Width 24 | 1† |  |  |  |  |  |  |  |  |  |
|  | Width 64 | 1† |  |  |  |  |  |  |  |  |  |
|  | No slope channel | 1† |  |  |  |  |  |  |  |  |  |

#### Table L-R.5 Flow-matching group under every inference mode

Only rows that have a velocity branch can be run in the flow modes; `aux_only` has none and is shown in `aux` mode only. This is where `no_vsmooth` and `fm_loss_off` can differ from `full`: in `aux` mode they are expected to match it.

| Variant | Seeds | Split test: F1 aux ↑ | F1 released ↑ | F1 inverse ↑ | Noise sd (flow) | Official test: F1 aux ↑ | F1 released ↑ | F1 inverse ↑ | Noise sd (flow) |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Full TriEncoderCFMNet** | 2 |  |  |  |  |  |  |  |  |
| No CFM branch | 1† |  | n/a | n/a | n/a |  | n/a | n/a | n/a |
| CFM loss off | 1† |  |  |  |  |  |  |  |  |
| No velocity smoothness | 1† |  |  |  |  |  |  |  |  |

#### Table L-R.6 What each row must show on Landslide4Sense (no numbers)

| Variant | Information still available on L4S | F1 / IoU | Precision | Recall | Image level | Why (logic of the model on this dataset) |
|:--|:--|:--|:--|:--|:--|:--|
| **Full TriEncoderCFMNet** | RGB, DEM, internal slope, NDVI, B13 slope (context = R, G, B, NDVI, B13, B14) | reference | reference | reference | reference | 10 m Sentinel-2 (upsampled 128 → 256): a scar is a few pixels wide, so spectral (NDVI) and terrain cues matter more than texture |
| w/o RGB encoder | everything: RGB still enters through the context stream | no change or small drop | = | = | = | no information is lost (RGB is in the context); at 10 m the optical texture adds little |
| w/o DEM encoder | everything: DEM (B14) and slope (B13) still enter through the context; only the internal Sobel slope is lost | no change or small drop | = | = or ↓ | = | DEM and slope still reach the model through B13 and B14 in the context; only the internal Sobel slope is lost |
| w/o context encoder | RGB, DEM, internal slope; **NDVI and B13 are lost** (NDVI exists only in the context stream) | **large drop** (the decisive L4S stream row) | ↓ | **↓** (vegetation loss is the main scar cue at 10 m) | Sens ↓ | NDVI exists only in the context stream, so this row removes NDVI and B13 together |
| RGB encoder only | RGB only | **largest drop** | ↓↓ | ↓↓ | Sens ↓, AUROC ↓ | 3 visible bands at 10 m are the weakest input in the study |
| Context encoder only | RGB, NDVI, B13 slope, DEM, early-fused in one encoder (almost all information) | small drop or no change | = | = | ≈ full | the context encoder alone sees almost all information; a near-full score means the separate encoders matter only on Bijie |
| No topography (information) | RGB + NDVI (DEM stream zeroed, context B13 and B14 zeroed) | drop | ↓ (flat-terrain false alarms) | ↓ | Spec ↓ | terrain removed but NDVI kept; compare with No NDVI to rank the two kinds of information |
| No NDVI (information) *proposed* | RGB, DEM, both slopes; NDVI lost | drop (proposed) | ↓ | ↓ | Sens ↓ | the only row that separates NDVI from slope/DEM inside the context; without it a drop in 'w/o context encoder' cannot be attributed |
| Mean fusion | everything (architecture / loss change only) | small drop | ↓ | = | AUROC ↓ | streams carry less duplicated information on L4S than on Bijie |
| Concat fusion | everything (architecture / loss change only) | small drop or no change | = | = | = | learned linear mix versus gating |
| Channel-gate fusion | everything (architecture / loss change only) | no change | = | = | = | a per-pixel gamma has little to resolve when a scar spans a few upsampled pixels |
| No CFM branch | everything (architecture / loss change only) | drop if CFM is a contribution | = | ↓ | = | the pilot showed no drop; the paper regime decides |
| CFM loss off | everything (architecture / loss change only) | ≈ No CFM branch | = | ↓ | = | separates FM supervision from the extra parameters |
| No geomorphological term | everything (architecture / loss change only) | small drop or no change | ↓ | = | Spec ↓ | the DEM gradient at 10 m (upsampled) is smooth, so the edge prior is weaker than on Bijie |
| No velocity smoothness | everything (architecture / loss change only) | no change (aux mode) | = | = | = | acts only on the flow field; see the CFM-modes table |
| BCE + Dice | everything (architecture / loss change only) | no change or small drop | ↓ | ↑ | Spec ↓ | the FP-penalising Tversky should buy precision |
| Symmetric Tversky | everything (architecture / loss change only) | no change | ↓ | ↑ | = | same reading as BCE + Dice |
| Width 24 | everything (architecture / loss change only) | small drop | = | ↓ | = | 2,660 training patches |
| Width 64 | everything (architecture / loss change only) | no change | = | = | = | saturation |
| No slope channel | everything: slope still enters as B13 in the context | no change | = | = | = | the slope still arrives as B13; a drop here would mean the internal Sobel slope differs usefully from B13 |

### 18.6 Are the conclusions the same across sets? (filled last)

One row per ablation claim. Each cell is the size class (large drop / small drop / no change / gain) taken from the
`full`-relative Δ of the named table. A claim is called **robust** only if the cells agree in direction across both
datasets in the paper regime (or the disagreement is explained by the information difference in 18.1, item 1).

| Claim (component) | Row(s) | B-P Bijie test | B-P Sikkim | L-P split test | L-P official test | B-R Bijie test (pilot) | L-R official test (pilot) | Robust? |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| dedicated optical encoder | w/o RGB encoder | | | | | | | |
| dedicated terrain encoder | w/o DEM encoder | | | | | | | |
| third (context) stream | w/o context encoder | | | | | | | |
| topography is informative | No topography | | | | | | | |
| vegetation signal (L4S only) | No NDVI *proposed* | n/a | n/a | | | n/a | n/a | |
| multimodality | RGB encoder only | | | | | | | |
| separate encoders vs early fusion | Context encoder only | | | | | | | |
| gated fusion | Mean / Concat fusion | | | | | | | |
| spatial gamma | Channel-gate fusion | | | | | | | |
| CFM branch | No CFM branch, CFM loss off | | | | | | | |
| geomorphological prior | No geomorphological term | | | | | | | |
| asymmetric Tversky | BCE + Dice, Symmetric Tversky | | | | | | | |
| capacity | Width 24 / 64 | | | | | | | |
| explicit slope channel | No slope channel | | | | | | | |

### 18.7 Baselines: one set per dataset and regime

Paper regime = the manuscript settings (as for our model). Repo regime = the settings in the released baseline code (100 epochs, batch 32, Adam, no scheduler). A repo-regime row is filled **only** for a baseline whose paper-regime verification failed (|ΔF1| > 0.06 in Table S1); the other cells stay empty and are marked "not needed". Our model is trained only in the paper regime, so it appears as a reference row in both regimes.

#### Table BL-B-P.1 Bijie, baselines, paper regime: verification and in-domain test

| Model | Input | Seeds | Best Epoch | Val F1, manuscript metric | Manuscript F1 | ΔF1 vs manuscript | Verdict | Test Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | F1 − ours |
|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | RGB | 3 |  |  |  |  |  |  |  |  |  |  |  |  |
| LinkNet | RGB | 3 |  |  |  |  |  |  |  |  |  |  |  |  |
| DeepLabV3 (ResNet-50) | RGB | 3 |  |  |  |  |  |  |  |  |  |  |  |  |
| Transformer-UNet ‡ | RGB | 3 |  |  |  |  |  |  |  |  |  |  |  |  |
| Dual-Stream UNet | RGB / DEM ×3 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |
| Dual-Stream Gated (DiGATe) | RGB / DEM ×3 | 3 |  |  |  |  |  |  |  |  |  |  |  |  |
| *TriEncoderCFMNet full (paper regime, reference)* | RGB / DEM / RGB ‖ DEM | 3 |  |  |  |  |  |  |  |  |  |  |  | — |

#### Table BL-B-P.2 Bijie, baselines, paper regime: image level and Sikkim zero-shot

| Model | Bijie test: Sens ↑ | Spec ↑ | AUROC ↑ | Sikkim all: Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | Transfer ratio ↑ | Sikkim QC: F1 ↑ | Sikkim: Sens ↑ | Spec ↑ | AUROC ↑ | F1 DEM off (dual-stream only) | Calibration gap |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet |  |  |  |  |  |  |  |  |  |  |  |  | n/a (no DEM) |  |
| LinkNet |  |  |  |  |  |  |  |  |  |  |  |  | n/a (no DEM) |  |
| DeepLabV3 (ResNet-50) |  |  |  |  |  |  |  |  |  |  |  |  | n/a (no DEM) |  |
| Transformer-UNet ‡ |  |  |  |  |  |  |  |  |  |  |  |  | n/a (no DEM) |  |
| Dual-Stream UNet |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Dual-Stream Gated (DiGATe) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| *TriEncoderCFMNet full (paper regime, reference)* |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

#### Table BL-B-R.1 Bijie, baselines, repo regime (fallback): verification and in-domain test

| Model | Input | Seeds | Best Epoch | Val F1, manuscript metric | Manuscript F1 | ΔF1 vs manuscript | Verdict | Test Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | F1 − ours |
|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | RGB | as needed |  |  |  |  |  |  |  |  |  |  |  |  |
| LinkNet | RGB | as needed |  |  |  |  |  |  |  |  |  |  |  |  |
| DeepLabV3 (ResNet-50) | RGB | as needed |  |  |  |  |  |  |  |  |  |  |  |  |
| Transformer-UNet ‡ | RGB | as needed |  |  |  |  |  |  |  |  |  |  |  |  |
| Dual-Stream UNet | RGB / DEM ×3 | as needed |  |  |  |  |  |  |  |  |  |  |  |  |
| Dual-Stream Gated (DiGATe) | RGB / DEM ×3 | as needed |  |  |  |  |  |  |  |  |  |  |  |  |
| *TriEncoderCFMNet full (paper regime, reference)* | RGB / DEM / RGB ‖ DEM | as needed |  |  |  |  |  |  |  |  |  |  |  | — |

#### Table BL-B-R.2 Bijie, baselines, repo regime (fallback): image level and Sikkim zero-shot

| Model | Bijie test: Sens ↑ | Spec ↑ | AUROC ↑ | Sikkim all: Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | Transfer ratio ↑ | Sikkim QC: F1 ↑ | Sikkim: Sens ↑ | Spec ↑ | AUROC ↑ | F1 DEM off (dual-stream only) | Calibration gap |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet |  |  |  |  |  |  |  |  |  |  |  |  | n/a (no DEM) |  |
| LinkNet |  |  |  |  |  |  |  |  |  |  |  |  | n/a (no DEM) |  |
| DeepLabV3 (ResNet-50) |  |  |  |  |  |  |  |  |  |  |  |  | n/a (no DEM) |  |
| Transformer-UNet ‡ |  |  |  |  |  |  |  |  |  |  |  |  | n/a (no DEM) |  |
| Dual-Stream UNet |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Dual-Stream Gated (DiGATe) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| *TriEncoderCFMNet full (paper regime, reference)* |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

#### Table BL-L-P.1 Landslide4Sense, baselines, paper regime: verification and in-domain test

| Model | Input | Seeds | Best Epoch | Val F1, manuscript metric | Manuscript F1 | ΔF1 vs manuscript | Verdict | Split test F1 ↑ | Split IoU ↑ | Official Accuracy ↑ | Official Precision ↑ | Official Recall ↑ | Official F1 ↑ | Official IoU ↑ | Official F1 95 % CI | Official F1 − ours |
|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | B4, B3, B2, B11, B12, B8A | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LinkNet | B4, B3, B2 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| DeepLabV3 (ResNet-50) | B8 (NIR), B3, B2 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Transformer-UNet ‡ | B4, B3, B2 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Dual-Stream UNet | RGB / NDVI, B13, B14 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Dual-Stream Gated (DiGATe) | RGB / NDVI, B13, B14 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| *TriEncoderCFMNet full (paper regime, reference)* | RGB / B14 / R, G, B, NDVI, B13, B14 | 1† |  |  |  |  |  |  |  |  |  |  |  |  |  | — |

#### Table BL-L-P.2 Landslide4Sense, baselines, paper regime: image level

| Model | Split test: Sens ↑ | Spec ↑ | AUROC ↑ | Official test: Sens ↑ | Spec ↑ | AUROC ↑ |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet |  |  |  |  |  |  |
| LinkNet |  |  |  |  |  |  |
| DeepLabV3 (ResNet-50) |  |  |  |  |  |  |
| Transformer-UNet ‡ |  |  |  |  |  |  |
| Dual-Stream UNet |  |  |  |  |  |  |
| Dual-Stream Gated (DiGATe) |  |  |  |  |  |  |
| *TriEncoderCFMNet full (paper regime, reference)* |  |  |  |  |  |  |

#### Table BL-L-R.1 Landslide4Sense, baselines, repo regime (fallback): verification and in-domain test

| Model | Input | Seeds | Best Epoch | Val F1, manuscript metric | Manuscript F1 | ΔF1 vs manuscript | Verdict | Split test F1 ↑ | Split IoU ↑ | Official Accuracy ↑ | Official Precision ↑ | Official Recall ↑ | Official F1 ↑ | Official IoU ↑ | Official F1 95 % CI | Official F1 − ours |
|:--|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | B4, B3, B2, B11, B12, B8A | as needed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LinkNet | B4, B3, B2 | as needed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| DeepLabV3 (ResNet-50) | B8 (NIR), B3, B2 | as needed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Transformer-UNet ‡ | B4, B3, B2 | as needed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Dual-Stream UNet | RGB / NDVI, B13, B14 | as needed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Dual-Stream Gated (DiGATe) | RGB / NDVI, B13, B14 | as needed |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| *TriEncoderCFMNet full (paper regime, reference)* | RGB / B14 / R, G, B, NDVI, B13, B14 | as needed |  |  |  |  |  |  |  |  |  |  |  |  |  | — |

#### Table BL-L-R.2 Landslide4Sense, baselines, repo regime (fallback): image level

| Model | Split test: Sens ↑ | Spec ↑ | AUROC ↑ | Official test: Sens ↑ | Spec ↑ | AUROC ↑ |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet |  |  |  |  |  |  |
| LinkNet |  |  |  |  |  |  |
| DeepLabV3 (ResNet-50) |  |  |  |  |  |  |
| Transformer-UNet ‡ |  |  |  |  |  |  |
| Dual-Stream UNet |  |  |  |  |  |  |
| Dual-Stream Gated (DiGATe) |  |  |  |  |  |  |
| *TriEncoderCFMNet full (paper regime, reference)* |  |  |  |  |  |  |

No Landslide4Sense-trained model is tested on Sikkim: see section 18.1, item 3.

### 18.8 Optional: Bijie-trained models on the Landslide4Sense official test (second zero-shot target)

Not scheduled. It needs no training: every Bijie checkpoint reads RGB + DEM, and L4S provides both (B4, B3, B2 and B14), so the context stream can be built exactly as on Bijie (RGB ‖ DEM). It would show whether the Sikkim conclusions hold for a second target that differs in sensor (Sentinel-2), resolution (10 m, about 12× coarser than Bijie) and region (several countries). The resolution gap is large, so a low absolute F1 is expected for every model; the comparison of interest is the ranking and the transfer ratio. It is worth running only if a reviewer asks for more than one transfer target.

| Model / variant | Seeds | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | Transfer ratio (L4S F1 / Bijie F1) ↑ | Sens ↑ | Spec ↑ | AUROC ↑ |
|:--|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Full TriEncoderCFMNet** |  |  |  |  |  |  |  |  |  |  |  |
| w/o RGB encoder |  |  |  |  |  |  |  |  |  |  |  |
| w/o DEM encoder |  |  |  |  |  |  |  |  |  |  |  |
| w/o context encoder |  |  |  |  |  |  |  |  |  |  |  |
| RGB encoder only |  |  |  |  |  |  |  |  |  |  |  |
| No topography (information) |  |  |  |  |  |  |  |  |  |  |  |
| Mean fusion |  |  |  |  |  |  |  |  |  |  |  |
| No geomorphological term |  |  |  |  |  |  |  |  |  |  |  |
| UNet (RGB-only Bijie model) |  |  |  |  |  |  |  |  |  |  |  |
| DeepLabV3 (ResNet-50) |  |  |  |  |  |  |  |  |  |  |  |
| Dual-Stream UNet |  |  |  |  |  |  |  |  |  |  |  |
| Dual-Stream Gated (DiGATe) |  |  |  |  |  |  |  |  |  |  |  |

# Part V: why each benchmark and each split exists, the baseline comparison on Bijie, Landslide4Sense and Sikkim, and the experimental details (added 2026-12-18)

Part V brings together, in one place, the reasoning behind the comparison with other models and behind every evaluation split, the comparative tables of the retrained baseline models on all three datasets, and the experimental details of our own runs (the ablation campaign and the Sikkim test).

* **Baselines:** only their *results* are given here (sections 19.3-19.5). Their training settings are in section 15.3-15.4 and are not repeated.
* **Our model (TriEncoderCFMNet):** only its *experimental details* are given here (sections 19.7-19.8): seeds, parameters, epochs, thresholds, checkpoints, procedures. Its row in every comparative table is deliberately left empty; the numbers are entered at the writing stage from the same result files, with the same protocol.
* Every value below is computed from `rigor_revision/results/baselines_paper/<dataset>/<model>/seed*/result.json` by `tools/benchmark_section.py`. It is a snapshot of 2026-12-18; all baseline runs had finished.

## 19. Benchmarks, splits, the Sikkim comparison and experimental details

### 19.1 Why each benchmark model is in the comparison

A comparison table is only convincing if every competitor answers a specific question about our design. The six retrained models were chosen (by the manuscript) and kept (by this revision) because each one isolates one alternative explanation for any gain our model shows.

| Benchmark model | What it is (in the released code) | Why it is in the comparison: the question it answers | What a reader learns if it matches or beats our model |
|:--|:--|:--|:--|
| UNet | 4-level encoder-decoder with skip connections, base width 32, trained from scratch | The standard reference in landslide segmentation (also the reference model of the Landslide4Sense paper). It answers: *is a plain, well-trained encoder-decoder already enough?* On L4S it gets six spectral bands (B4, B3, B2, B11, B12, B8A), the richest spectral input of any model. | Multimodal streams, gated fusion and flow matching add nothing beyond a careful single-stream baseline. |
| LinkNet | Light encoder-decoder (4 strided convolutions, 4 transposed convolutions), 0.56 M parameters | The parameter-efficiency lower bound, and a reference model of the Landslide4Sense paper. It answers: *how far does a very small model get?* | Model size and architecture matter little on this task. |
| DeepLabV3 (ResNet-50) | ResNet-50 backbone with atrous spatial pyramid pooling, 39.6 M parameters, from scratch | The high-capacity, multi-scale-context competitor, and the manuscript's strongest Bijie baseline. It answers: *does sheer capacity and a large receptive field beat a lightweight multimodal design?* | Capacity, not modality, drives in-domain accuracy. |
| Transformer-UNet stand-in | The UNet above plus 4-head self-attention at the bottleneck | Represents the attention-based family (TransUNet, ShapeFormer, RMAU-Net, DEP-UNet, EMR-HRNet, GMNet in the manuscript). It answers: *does global self-attention help more than our streams and fusion?* Because one network stands behind six manuscript rows, the paper must either replace them with the original implementations or merge them into one disclosed row. | Global context alone explains the gains. |
| Dual-Stream UNet | Two UNets (optical and terrain), outputs concatenated, 1x1 head | The direct *two-stream, no-gating* control. It answers: *is it the third (context) stream and the gated fusion that matter, or simply giving the network a DEM?* | "RGB + DEM in two streams" is enough; the third stream and the gate are not contributions. |
| Dual-Stream Gated (DiGATe) | Two EfficientNet-B4 encoders (ImageNet-pretrained, frozen) with a gated fusion module, deep supervision | The closest published design to ours (gated fusion of optical and terrain streams), and the only pretrained competitor. It answers: *does our from-scratch trimodal gating beat a pretrained bimodal gate?* | Pretrained features and a two-way gate give the same benefit with fewer design components. |

**Why the baselines were retrained instead of copied from the manuscript.**
1. **No held-out test.** The manuscript's numbers are best-epoch *validation* scores, averaged per image, which inflates them (section M.3). They are not test results.
2. **Same conditions.** A fair comparison needs every model on the same split, with the same metric and the same untouched test images.
3. **Sikkim needs checkpoints.** A model whose weights do not exist cannot be tested in a new region.

**Why the retrained baselines were checked against the manuscript before being used (verification).**
1. **The risk.** A retrained baseline that is accidentally weaker than the published one (a bug, a wrong setting, a missing input band) would make our model look better than it is.
2. **The check.** Before any baseline result was accepted, its best-epoch validation score was computed with *the manuscript's own metric* and compared with the manuscript's number.
3. **The rule.**
   * within 0.03 F1: "reproduced";
   * within 0.06 F1: "close";
   * otherwise "not reproduced", in which case the model was to be retrained with the released code's own settings (the repo regime).
4. **The outcome.** No baseline needed that fallback (tables below).

#### Table V-1. Verification on Bijie: manuscript metric, best-epoch validation (554 images)

| Manuscript row | Manuscript best epoch | Manuscript F1 | Manuscript IoU | Retrained seeds | Retrained best epochs | Retrained Precision | Retrained Recall | Retrained F1 | Retrained IoU | ΔF1 | Verdict |
|:--|--:|:--:|:--:|--:|:--|:--:|:--:|:--:|:--:|:--:|:--|
| UNet | 79 | 0.873 | 0.842 | 3 | 101, 149, 115 | 0.910 ± 0.017 | 0.933 ± 0.012 | 0.881 ± 0.004 | 0.852 ± 0.005 | +0.008 | reproduced |
| LinkNet | not in the manuscript's Bijie table | - | - | 3 | 1, 6, 4 | 0.859 ± 0.245 | 0.767 ± 0.060 | 0.659 ± 0.128 | 0.650 ± 0.144 | - | nothing to verify against |
| DeepLabV3+ | 92 | 0.927 | 0.899 | 3 | 143, 107, 147 | 0.952 ± 0.006 | 0.963 ± 0.004 | 0.942 ± 0.002 | 0.919 ± 0.002 | +0.015 | reproduced |
| TransUNet ² | 89 | 0.845 | 0.815 | 3 | 142, 140, 148 | 0.888 ± 0.030 | 0.920 ± 0.009 | 0.850 ± 0.019 | 0.820 ± 0.020 | +0.005 | reproduced |
| ShapeFormer ² | 86 | 0.840 | 0.810 | 3 | 142, 140, 148 | 0.888 ± 0.030 | 0.920 ± 0.009 | 0.850 ± 0.019 | 0.820 ± 0.020 | +0.010 | reproduced |
| RMAU-Net ² | 77 | 0.830 | 0.798 | 3 | 142, 140, 148 | 0.888 ± 0.030 | 0.920 ± 0.009 | 0.850 ± 0.019 | 0.820 ± 0.020 | +0.020 | reproduced |
| DEP-UNet ² | 96 | 0.831 | 0.799 | 3 | 142, 140, 148 | 0.888 ± 0.030 | 0.920 ± 0.009 | 0.850 ± 0.019 | 0.820 ± 0.020 | +0.019 | reproduced |
| EMR-HRNet ² | 89 | 0.846 | 0.818 | 3 | 142, 140, 148 | 0.888 ± 0.030 | 0.920 ± 0.009 | 0.850 ± 0.019 | 0.820 ± 0.020 | +0.004 | reproduced |
| GMNet ² | 75 | 0.855 | 0.825 | 3 | 142, 140, 148 | 0.888 ± 0.030 | 0.920 ± 0.009 | 0.850 ± 0.019 | 0.820 ± 0.020 | -0.005 | reproduced |
| Dual-Stream UNet | 58 | 0.875 | 0.843 | 3 | 98, 94, 124 | 0.915 ± 0.020 | 0.931 ± 0.017 | 0.884 ± 0.010 | 0.856 ± 0.009 | +0.009 | reproduced |
| Dual-Stream Gated (DiGATe) | 99 | 0.897 | 0.869 | 3 | 68, 130, 149 | 0.926 ± 0.010 | 0.939 ± 0.006 | 0.903 ± 0.011 | 0.875 ± 0.012 | +0.006 | reproduced |

#### Table V-2. Verification on Landslide4Sense: manuscript metric, best-epoch validation (760 patches)

| Manuscript row | Manuscript best epoch | Manuscript F1 | Manuscript IoU | Retrained seeds | Retrained best epochs | Retrained Precision | Retrained Recall | Retrained F1 | Retrained IoU | ΔF1 | Verdict |
|:--|--:|:--:|:--:|--:|:--|:--:|:--:|:--:|:--:|:--:|:--|
| UNet | 93 | 0.680 | 0.611 | 1 | 171 | 0.687 | 0.802 | 0.657 | 0.581 | -0.023 | reproduced |
| LinkNet | 99 | 0.431 | 0.359 | 1 | 141 | 0.537 | 0.718 | 0.481 | 0.406 | +0.050 | close |
| DeepLabV3+ | 85 | 0.710 | 0.636 | 1 | 91 | 0.744 | 0.776 | 0.691 | 0.614 | -0.019 | reproduced |
| TransUNet ² | 92 | 0.619 | 0.551 | 1 | 97 | 0.682 | 0.743 | 0.592 | 0.521 | -0.027 | reproduced |
| ShapeFormer ² | 95 | 0.632 | 0.560 | 1 | 97 | 0.682 | 0.743 | 0.592 | 0.521 | -0.040 | close |
| RMAU-Net ² | 83 | 0.618 | 0.548 | 1 | 97 | 0.682 | 0.743 | 0.592 | 0.521 | -0.026 | reproduced |
| DEP-UNet ² | 82 | 0.603 | 0.535 | 1 | 97 | 0.682 | 0.743 | 0.592 | 0.521 | -0.011 | reproduced |
| EMR-HRNet ² | 94 | 0.627 | 0.557 | 1 | 97 | 0.682 | 0.743 | 0.592 | 0.521 | -0.035 | close |
| GMNet ² | 79 | 0.616 | 0.545 | 1 | 97 | 0.682 | 0.743 | 0.592 | 0.521 | -0.024 | reproduced |
| Dual-Stream UNet | 95 | 0.656 | 0.581 | 1 | 77 | 0.675 | 0.810 | 0.656 | 0.577 | -0.000 | reproduced |
| Dual-Stream Gated (DiGATe) | 23 | 0.710 | 0.634 | 1 | 99 | 0.719 | 0.801 | 0.681 | 0.602 | -0.029 | reproduced |

**What the verification shows.**
* **Bijie:** every manuscript baseline row is reproduced within 0.03 F1.
* **L4S:** every row is reproduced or close. LinkNet is +0.050 above the manuscript; ShapeFormer and EMR-HRNet are −0.040 and −0.035, both mapped to the shared stand-in.
* **LinkNet on Bijie** has no manuscript row. Under the manuscript's training protocol it was unstable. Seed 0 collapsed to predicting nothing (best epoch 1; the manuscript metric still scores it 0.733, because it counts an empty prediction on an empty image as perfect). Seeds 1 and 2 reached test F1 0.17 and 0.31. Its Bijie numbers are reported as they are.

The retrained baselines are therefore faithful to the published ones, and every comparison below is against models that perform at least as well as the manuscript said they do.

### 19.2 Why each evaluation split exists

| Split | Size (landslide / non-landslide) | How it was made | Why it exists | What it cannot show |
|:--|:--|:--|:--|:--|
| Bijie train | 1,941 images | 70 % of the Bijie dataset, split seed 42 | fits the weights | - |
| Bijie validation | 554 images | 20 %, same split | **all choices**: the best epoch (checkpoint) and the decision threshold, chosen by pooled F1 over the threshold grid. Also used for the verification against the manuscript (Table V-1) | it cannot measure generalisation, because choices were made on it |
| **Bijie test** | 278 (77 / 201) | 10 %, same split, never seen during training or selection | the manuscript had no held-out test; this is the honest in-domain score. 201 landslide-free images make false alarms expensive, as in real mapping | performance outside the Bijie region |
| L4S train / validation | 2,660 / 760 patches | 70 / 20 % of the L4S training release, split seed 42 | same roles as for Bijie, so both datasets follow one protocol | - |
| **L4S split test** | 379 (223 / 156) | 10 % of the training release, never used for a choice | in-distribution test with the same split logic as Bijie, so the two datasets are directly comparable | it shares regions and acquisition conditions with the training patches |
| **L4S official test** | 800 (536 / 264) | the test set released by the Landslide4Sense organisers | the benchmark's own held-out test, never used for any choice; it makes our numbers comparable with the literature (Landslide4Sense paper) | - |
| **Sikkim, all chips** | 714 (238 / 476) | built for this revision (section 12): Heijenk 2022 expert polygons, Esri Wayback imagery, Copernicus DEM | **zero-shot cross-region test** in NE India: different country, sensor, DEM source and landslide inventory. It answers the reviewer's central objection that a paper claiming cross-regional segmentation had no cross-region experiment | in-domain accuracy |
| Sikkim QC subset | 532 (56 / 476) | positives whose scar is visible in the imagery (colour contrast ≥ 8, cloud < 5 %, brightness 30-190), rule fixed before any model was run | many 2011 polygons are revegetated or offset by 2014; this subset separates model error from label noise | it is small on the positive side (56) |
| Sikkim positives only / QC positives only | 238 / 56 | only the chips that contain a mapped landslide | outline quality where a landslide exists, without the false alarms of the clean chips | false-alarm behaviour |
| Sikkim negatives (through image specificity) | 476 | random clean chips > 300 m from any mapped landslide | false alarms on ordinary steep, vegetated terrain: the operational cost of a model | - |
| Sikkim with the DEM zeroed | 714 | same chips, DEM input set to zero at test time | how much a model *relies* on the DEM when the DEM source changes (Copernicus 30 m instead of Bijie's own DEM) | - |
| Sikkim oracle threshold | 714 | best F1 over the threshold grid *on Sikkim* | separates a calibration problem (wrong threshold) from a recognition problem (wrong features). Reported only as an upper bound, never as a result | it is not a valid zero-shot score |

### 19.3 Comparative tables: Bijie (baselines)

**Why these tables were created.** They are the paper's in-domain comparison on Bijie, now on an untouched test set with pooled pixel metrics. Before, the comparison used best-epoch validation scores averaged per image. The threshold of each run is the one chosen on Bijie validation and frozen.

#### Table V-3. Bijie held-out test (278 images: 77 landslide, 201 non-landslide), pooled pixel metrics, mean ± sd over training seeds

| Model | Input | Seeds | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | F1 per landslide image ↑ | Threshold (frozen from val) |
|:--|:--|--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | RGB | 3 | 0.986 ± 0.001 | 0.744 ± 0.006 | 0.746 ± 0.028 | 0.745 ± 0.017 | 0.593 ± 0.021 | [0.689, 0.790] | 0.734 ± 0.026 | 0.95, 0.01, 0.875 |
| LinkNet | RGB | 3 | 0.932 ± 0.049 | 0.115 ± 0.120 | 0.293 ± 0.254 | 0.159 ± 0.154 | 0.092 ± 0.091 | [0.124, 0.196] | 0.253 ± 0.220 | 0.01, 0.95, 0.95 |
| DeepLabV3 (ResNet-50) ¹ | RGB | 3 | 0.991 ± 0.001 | 0.833 ± 0.027 | 0.860 ± 0.020 | 0.846 ± 0.017 | 0.734 ± 0.026 | [0.805, 0.877] | 0.837 ± 0.012 | 0.775, 0.95, 0.95 |
| Transformer-UNet stand-in ² | RGB | 3 | 0.981 ± 0.002 | 0.653 ± 0.034 | 0.701 ± 0.045 | 0.676 ± 0.038 | 0.512 ± 0.044 | [0.606, 0.733] | 0.651 ± 0.052 | 0.15, 0.1, 0.95 |
| Dual-Stream UNet | RGB / DEM ×3 | 3 | 0.987 ± 0.001 | 0.771 ± 0.016 | 0.759 ± 0.016 | 0.765 ± 0.016 | 0.619 ± 0.021 | [0.715, 0.808] | 0.764 ± 0.008 | 0.075, 0.05, 0.2 |
| Dual-Stream Gated (DiGATe) | RGB / DEM ×3 | 3 | 0.987 ± 0.001 | 0.763 ± 0.031 | 0.761 ± 0.025 | 0.761 ± 0.010 | 0.615 ± 0.013 | [0.703, 0.808] | 0.745 ± 0.011 | 0.95, 0.775, 0.95 |
| **TriEncoderCFMNet (ours)** ³ | | | | | | | | | | |

¹ Called DeepLabV3+ in the manuscript; the released code trains torchvision `deeplabv3_resnet50` (DeepLabV3, no V3+ decoder), without pretraining.  
² One network stands behind the manuscript's six rows TransUNet, ShapeFormer, RMAU-Net, DEP-UNet, EMR-HRNet and GMNet (section 9.4).  
³ Our model's row is left empty in Part V on purpose; its numbers are entered at the writing stage, from the same result files and with the same protocol.

#### Table V-4. Bijie test: image-level landslide presence detection (an image is flagged if ≥ 20 pixels are predicted landslide)

| Model | Seeds | Bijie test: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ |
|:--|--:|:--:|:--:|:--:|:--:|
| UNet | 3 | 0.970 ± 0.015 | 0.887 ± 0.003 | 0.113 ± 0.003 | 0.972 ± 0.001 |
| LinkNet | 3 | 0.636 ± 0.552 | 0.512 ± 0.423 | 0.488 ± 0.423 | 0.651 ± 0.012 |
| DeepLabV3 (ResNet-50) ¹ | 3 | 0.983 ± 0.007 | 0.965 ± 0.005 | 0.035 ± 0.005 | 0.987 ± 0.004 |
| Transformer-UNet stand-in ² | 3 | 0.926 ± 0.042 | 0.872 ± 0.006 | 0.128 ± 0.006 | 0.938 ± 0.019 |
| Dual-Stream UNet | 3 | 0.970 ± 0.007 | 0.912 ± 0.003 | 0.088 ± 0.003 | 0.959 ± 0.006 |
| Dual-Stream Gated (DiGATe) | 3 | 0.965 ± 0.020 | 0.944 ± 0.032 | 0.056 ± 0.032 | 0.978 ± 0.013 |
| **TriEncoderCFMNet (ours)** ³ | | | | | |

**Reading (baselines only).**
* DeepLabV3 is the strongest baseline on Bijie by a wide margin.
* UNet, Dual-Stream UNet and DiGATe form a second group.
* The Transformer-UNet stand-in is below UNet.
* LinkNet's mean and its large sd come from the collapsed seed 0 and a weak seed 1.
* The thresholds differ widely between models (0.01-0.95). That is why each run's threshold is chosen on validation and frozen, never fixed at 0.5.
* Many baseline runs choose 0.95, the top of the grid; on L4S all six do. Their Tversky loss (β 0.7 on missed pixels) pushes probabilities up, so their best threshold may lie above the grid. The grid is kept identical for every model, and this is stated in the paper rather than tuned per model.

### 19.4 Comparative tables: Landslide4Sense (baselines)

**Why these tables were created.**
* **Two test sets.** The split test uses the same protocol as Bijie. The official test is the benchmark's own held-out set and the one comparable with the literature.
* **Gap between them.** A large gap between the two shows how much the in-distribution split flatters a model.
* **Seeds.** One training seed per model (200 epochs each); sd columns are therefore absent.

#### Table V-5. Landslide4Sense held-out split test (379 patches: 223 landslide, 156 non-landslide)

| Model | Input | Seeds | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | F1 per landslide image ↑ | Threshold (frozen from val) |
|:--|:--|--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | B4, B3, B2, B11, B12, B8A | 1 | 0.983 | 0.634 | 0.792 | 0.704 | 0.543 | [0.671, 0.733] | 0.568 | 0.95 |
| LinkNet | B4, B3, B2 | 1 | 0.973 | 0.488 | 0.657 | 0.560 | 0.389 | [0.515, 0.602] | 0.488 | 0.95 |
| DeepLabV3 (ResNet-50) ¹ | B8, B3, B2 | 1 | 0.983 | 0.652 | 0.745 | 0.696 | 0.533 | [0.668, 0.720] | 0.532 | 0.95 |
| Transformer-UNet stand-in ² | B4, B3, B2 | 1 | 0.977 | 0.549 | 0.753 | 0.635 | 0.465 | [0.595, 0.671] | 0.509 | 0.95 |
| Dual-Stream UNet | RGB / NDVI, B13, B14 | 1 | 0.984 | 0.666 | 0.776 | 0.717 | 0.559 | [0.688, 0.743] | 0.582 | 0.95 |
| Dual-Stream Gated (DiGATe) | RGB / NDVI, B13, B14 | 1 | 0.984 | 0.679 | 0.762 | 0.718 | 0.560 | [0.689, 0.744] | 0.568 | 0.95 |
| **TriEncoderCFMNet (ours)** ³ | | | | | | | | | | |

#### Table V-6. Landslide4Sense official test (800 patches: 536 landslide, 264 non-landslide; never used for any choice)

| Model | Input | Seeds | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | F1 per landslide image ↑ | Threshold (frozen from val) |
|:--|:--|--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | B4, B3, B2, B11, B12, B8A | 1 | 0.980 | 0.468 | 0.571 | 0.514 | 0.346 | [0.470, 0.555] | 0.489 | 0.95 |
| LinkNet | B4, B3, B2 | 1 | 0.979 | 0.444 | 0.468 | 0.455 | 0.295 | [0.417, 0.495] | 0.400 | 0.95 |
| DeepLabV3 (ResNet-50) ¹ | B8, B3, B2 | 1 | 0.983 | 0.543 | 0.481 | 0.510 | 0.342 | [0.460, 0.557] | 0.439 | 0.95 |
| Transformer-UNet stand-in ² | B4, B3, B2 | 1 | 0.983 | 0.578 | 0.373 | 0.454 | 0.293 | [0.394, 0.508] | 0.382 | 0.95 |
| Dual-Stream UNet | RGB / NDVI, B13, B14 | 1 | 0.984 | 0.582 | 0.614 | 0.598 | 0.426 | [0.549, 0.642] | 0.503 | 0.95 |
| Dual-Stream Gated (DiGATe) | RGB / NDVI, B13, B14 | 1 | 0.985 | 0.613 | 0.608 | 0.611 | 0.439 | [0.558, 0.660] | 0.502 | 0.95 |
| **TriEncoderCFMNet (ours)** ³ | | | | | | | | | | |
| *Reference: U-Net, Ghorbanzadeh et al. 2022 (Table I)* | 14 bands | - | - | *0.799* | *0.622* | *0.699* | - | - | - | - |
| *Reference: ResU-Net, Ghorbanzadeh et al. 2022 (Table I)* | 14 bands | - | - | *0.761* | *0.677* | *0.717* | - | - | - | - |

The two reference rows are published numbers from the Landslide4Sense paper (different training protocol, all 14 bands). They are shown for context only.

#### Table V-7. Landslide4Sense: image-level detection, split test and official test

| Model | Seeds | Split test: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ | Official test: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ |
|:--|--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | 1 | 0.946 | 0.782 | 0.218 | 0.857 | 0.951 | 0.489 | 0.511 | 0.739 |
| LinkNet | 1 | 0.973 | 0.436 | 0.564 | 0.670 | 0.896 | 0.322 | 0.678 | 0.603 |
| DeepLabV3 (ResNet-50) ¹ | 1 | 0.879 | 0.885 | 0.115 | 0.897 | 0.808 | 0.761 | 0.239 | 0.800 |
| Transformer-UNet stand-in ² | 1 | 0.910 | 0.731 | 0.269 | 0.845 | 0.806 | 0.739 | 0.261 | 0.836 |
| Dual-Stream UNet | 1 | 0.928 | 0.763 | 0.237 | 0.885 | 0.924 | 0.708 | 0.292 | 0.855 |
| Dual-Stream Gated (DiGATe) | 1 | 0.892 | 0.795 | 0.205 | 0.878 | 0.894 | 0.750 | 0.250 | 0.846 |
| **TriEncoderCFMNet (ours)** ³ | | | | | | | | | |

**Reading (baselines only).**
* **Split test:** every baseline scores clearly higher on the split test than on the official test (F1 about 0.56-0.72 against 0.45-0.61). The official test is the harder and more honest benchmark.
* **Official test:** the two dual-stream models, which see NDVI, slope and DEM, lead.
* **Inputs are not matched:** UNet sees SWIR and DeepLabV3 sees near-infrared, while the single-stream RGB models see three visible bands only. The Input column must stay in the paper's table.

### 19.5 Comparative tables: Sikkim, NE India (baselines, zero-shot)

**Why these tables were created.**
* **The test.** Sikkim is the cross-region test that the paper's title promises. Every model in it was trained on Bijie only: no Sikkim image was used for training, validation, normalisation statistics or threshold choice. The threshold is the one each checkpoint chose on Bijie validation.
* **Same procedure for every model.** The baselines and our model were run through the same chips, the same subsets and the same metrics. This makes the Sikkim table a comparative table exactly like the Bijie and Landslide4Sense tables.
* **Why there are several tables.**
  * The all-chips table is the headline.
  * The subsets separate label noise from model error.
  * The transfer table says how much of each model's Bijie skill survives.
  * The DEM-off column shows which models depend on the terrain input.

#### Table V-8. Sikkim zero-shot, all 714 chips (238 landslide, 476 non-landslide), Bijie-trained checkpoints, threshold frozen from Bijie validation

| Model | Input | Seeds | Accuracy ↑ | Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | F1 95 % CI | F1 per landslide image ↑ | Threshold (frozen from val) |
|:--|:--|--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | RGB | 3 | 0.918 ± 0.002 | 0.219 ± 0.007 | 0.184 ± 0.014 | 0.200 ± 0.011 | 0.111 ± 0.007 | [0.172, 0.226] | 0.217 ± 0.008 | 0.95, 0.01, 0.875 |
| LinkNet | RGB | 3 | 0.912 ± 0.036 | 0.088 ± 0.079 | 0.096 ± 0.094 | 0.087 ± 0.076 | 0.047 ± 0.041 | [0.068, 0.108] | 0.095 ± 0.084 | 0.01, 0.95, 0.95 |
| DeepLabV3 (ResNet-50) ¹ | RGB | 3 | 0.929 ± 0.003 | 0.245 ± 0.008 | 0.135 ± 0.020 | 0.173 ± 0.014 | 0.095 ± 0.009 | [0.136, 0.210] | 0.147 ± 0.009 | 0.775, 0.95, 0.95 |
| Transformer-UNet stand-in ² | RGB | 3 | 0.926 ± 0.016 | 0.290 ± 0.073 | 0.176 ± 0.052 | 0.208 ± 0.016 | 0.116 ± 0.010 | [0.176, 0.242] | 0.201 ± 0.029 | 0.15, 0.1, 0.95 |
| Dual-Stream UNet | RGB / DEM ×3 | 3 | 0.900 ± 0.021 | 0.177 ± 0.047 | 0.195 ± 0.035 | 0.180 ± 0.010 | 0.099 ± 0.006 | [0.154, 0.204] | 0.225 ± 0.017 | 0.075, 0.05, 0.2 |
| Dual-Stream Gated (DiGATe) | RGB / DEM ×3 | 3 | 0.932 ± 0.006 | 0.310 ± 0.033 | 0.167 ± 0.030 | 0.215 ± 0.017 | 0.120 ± 0.011 | [0.171, 0.254] | 0.165 ± 0.026 | 0.95, 0.775, 0.95 |
| **TriEncoderCFMNet (ours)** ³ | | | | | | | | | | |

#### Table V-9. Sikkim: label-quality subsets and threshold calibration

| Model | Seeds | QC subset (532): Precision ↑ | Recall ↑ | F1 ↑ | IoU ↑ | Positives only (238): F1 ↑ | QC positives only (56): F1 ↑ | F1 at oracle threshold (upper bound) | Calibration gap (oracle − frozen) |
|:--|--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| UNet | 3 | 0.100 ± 0.009 | 0.249 ± 0.036 | 0.143 ± 0.016 | 0.077 ± 0.009 | 0.264 ± 0.015 | 0.330 ± 0.027 | 0.206 ± 0.010 | 0.007 ± 0.007 |
| LinkNet | 3 | 0.035 ± 0.037 | 0.100 ± 0.087 | 0.050 ± 0.049 | 0.026 ± 0.026 | 0.131 ± 0.120 | 0.157 ± 0.136 | 0.093 ± 0.081 | 0.006 ± 0.005 |
| DeepLabV3 (ResNet-50) ¹ | 3 | 0.104 ± 0.008 | 0.172 ± 0.025 | 0.129 ± 0.008 | 0.069 ± 0.005 | 0.215 ± 0.023 | 0.260 ± 0.025 | 0.188 ± 0.021 | 0.015 ± 0.011 |
| Transformer-UNet stand-in ² | 3 | 0.153 ± 0.056 | 0.231 ± 0.082 | 0.171 ± 0.021 | 0.094 ± 0.013 | 0.252 ± 0.043 | 0.308 ± 0.046 | 0.217 ± 0.013 | 0.009 ± 0.007 |
| Dual-Stream UNet | 3 | 0.073 ± 0.028 | 0.253 ± 0.040 | 0.110 ± 0.029 | 0.058 ± 0.016 | 0.271 ± 0.028 | 0.328 ± 0.023 | 0.183 ± 0.013 | 0.003 ± 0.003 |
| Dual-Stream Gated (DiGATe) | 3 | 0.178 ± 0.032 | 0.252 ± 0.039 | 0.206 ± 0.018 | 0.115 ± 0.011 | 0.250 ± 0.032 | 0.337 ± 0.034 | 0.220 ± 0.016 | 0.006 ± 0.002 |
| **TriEncoderCFMNet (ours)** ³ | | | | | | | | | |

#### Table V-10. Sikkim: image-level detection (all 714 chips)

| Model | Seeds | Sikkim: Sens ↑ | Spec ↑ | FAR ↓ | AUROC ↑ |
|:--|--:|:--:|:--:|:--:|:--:|
| UNet | 3 | 0.766 ± 0.010 | 0.428 ± 0.040 | 0.572 ± 0.040 | 0.636 ± 0.008 |
| LinkNet | 3 | 0.545 ± 0.473 | 0.629 ± 0.323 | 0.371 ± 0.323 | 0.611 ± 0.075 |
| DeepLabV3 (ResNet-50) ¹ | 3 | 0.452 ± 0.038 | 0.796 ± 0.032 | 0.204 ± 0.032 | 0.653 ± 0.011 |
| Transformer-UNet stand-in ² | 3 | 0.704 ± 0.067 | 0.548 ± 0.130 | 0.452 ± 0.130 | 0.662 ± 0.028 |
| Dual-Stream UNet | 3 | 0.787 ± 0.070 | 0.366 ± 0.099 | 0.634 ± 0.099 | 0.603 ± 0.021 |
| Dual-Stream Gated (DiGATe) | 3 | 0.517 ± 0.099 | 0.787 ± 0.076 | 0.213 ± 0.076 | 0.672 ± 0.011 |
| **TriEncoderCFMNet (ours)** ³ | | | | | |

#### Table V-11. Sikkim: how much in-domain skill transfers, and dependence on the DEM

| Model | Seeds | Bijie test F1 | Sikkim F1 (all 714) | Transfer ratio (Sikkim F1 / Bijie F1) | Sikkim F1, DEM zeroed | ΔF1 (DEM off − on) |
|:--|--:|:--:|:--:|:--:|:--:|:--:|
| UNet | 3 | 0.745 ± 0.017 | 0.200 ± 0.011 | 0.27 | n/a (no DEM input) | n/a |
| LinkNet | 3 | 0.159 ± 0.154 | 0.087 ± 0.076 | n/a (Bijie training unstable) | n/a (no DEM input) | n/a |
| DeepLabV3 (ResNet-50) ¹ | 3 | 0.846 ± 0.017 | 0.173 ± 0.014 | 0.20 | n/a (no DEM input) | n/a |
| Transformer-UNet stand-in ² | 3 | 0.676 ± 0.038 | 0.208 ± 0.016 | 0.31 | n/a (no DEM input) | n/a |
| Dual-Stream UNet | 3 | 0.765 ± 0.016 | 0.180 ± 0.010 | 0.24 | 0.170 ± 0.011 | -0.010 |
| Dual-Stream Gated (DiGATe) | 3 | 0.761 ± 0.010 | 0.215 ± 0.017 | 0.28 | 0.208 ± 0.020 | -0.007 |
| **TriEncoderCFMNet (ours)** ³ | | | | | | |

**Reading (baselines only).**
* **Every baseline loses most of its Bijie skill** in Sikkim: transfer ratios of about 0.2-0.3, Sikkim F1 about 0.17-0.22.
* **DeepLabV3 transfers worst.** It is the best model on Bijie and has the lowest transfer ratio, which is consistent with a high-capacity network fitting Bijie's appearance.
* **Label quality matters.** F1 on the 56 visible-scar positives is clearly higher than on all 238 positives for every model, so part of the drop is label noise (revegetated or offset 2011 scars), not model error.
* **Calibration is not the problem.** The oracle-threshold F1 is only slightly above the frozen-threshold F1, so the low scores come from features that do not transfer, not from a badly chosen threshold.
* **The dual-stream baselines barely use the DEM in Sikkim:** zeroing it lowers their F1 by only about 0.01.

### 19.6 Why only the Bijie-trained models were tested on Sikkim, and not the Landslide4Sense-trained ones

1. **The inputs do not exist in Sikkim.**
   * The Landslide4Sense-trained models need Sentinel-2 bands: our context stream needs NDVI, computed from near-infrared and red, plus the L4S slope band B13. The L4S baselines need SWIR (UNet), near-infrared (DeepLabV3) and NDVI (dual-stream).
   * The Sikkim chips are optical RGB imagery with a DEM: there is no near-infrared or SWIR band.
   * Feeding zeros or a synthetic NDVI would measure the effect of the substitution, not the model.
2. **The resolution does not match.**
   * L4S is 10 m Sentinel-2 (upsampled to 5 m effective pixels). Sikkim is about 1.06 m, and Bijie about 0.8 m.
   * A landslide that covers a few pixels in L4S covers hundreds in Sikkim, so an L4S model would be tested at a scale it never saw.
   * Bijie and Sikkim are both very-high-resolution RGB plus DEM, so the transfer question is about the *region*, not about the sensor.
3. **The Bijie input recipe can be reproduced exactly in Sikkim.**
   * The Bijie streams are RGB, DEM, and RGB ‖ DEM.
   * The Sikkim chips are built with the same three streams, the same channel order and the same per-channel min-max normalisation. Nothing is approximated.
4. **Within L4S, almost nothing is compatible.** Only two of our L4S ablation variants are free of NDVI (`rgb_only`, `no_ctx`). The L4S `full` model could never be run, so there would be nothing to compare them with.
5. **Fairness.** Every baseline is also tested on Sikkim from its Bijie-trained checkpoint, so all models in Tables V-8 to V-11 face the same source → target shift.

**Optional extension (not run).** The reverse direction is possible without new training: Bijie-trained models can read L4S's RGB and DEM bands. Section 18.8 describes it as an optional second transfer target.

### 19.7 Experimental details: the ablation campaign of our model

**Hardware and software.**
* **Hardware:** one NVIDIA Quadro RTX 5000 (16 GB), shared by up to four concurrent training jobs. Run times below therefore include contention.
* **Software:** PyTorch 2.14.1 (CUDA 13.0), conda environment `geology_sam`.
* **Scripts:** `rigor_revision/run_variant.py` (training and evaluation), `variants.py` (the variant registry) and `ablation_net.py` (TriEncoderCFMNet re-implemented from the released modules; parameter-identical to the released model, section 9.5).

**Training regimes.**

| Setting | Paper regime (main results) | Pilot regime (supplementary) |
|:--|:--|:--|
| Purpose | reproduce the manuscript's training exactly; all paper tables come from here | a short screening campaign that was run first; kept to show whether conclusions survive a change of training budget |
| Epochs | Bijie 150, L4S 200; no early stop (the best checkpoint is kept) | 40, early stop after 10 epochs without improvement |
| Batch size | 8 | 32 |
| Optimiser | AdamW, learning rate 3e-4, weight decay 1e-4 | same |
| Learning-rate schedule | ReduceLROnPlateau on validation pooled F1: factor 0.5, patience 15, cooldown 3, minimum 1e-7 | ReduceLROnPlateau, patience 3, cooldown 2 |
| Gradient clipping | 1.0 | 1.0 |
| Numerical precision | FP32 | FP16 autocast |
| Augmentation | `AugmentTripleStream`, p = 0.5 (identical transform applied to all three streams) | same |
| Loss | 2.0 · Tversky(α 0.6, β 0.4) + 1.0 · FM residual / 576 + 0.05 · velocity smoothness / 576 + 0.15 · geomorphological term (variants change one term, section 15.2) | same |
| Checkpoint selection | epoch with the highest validation pooled F1 (aux head) after the threshold sweep | same |
| Threshold | chosen on validation from {0.01, 0.02, 0.03, 0.05, 0.075, ..., 0.95}, frozen for every test set | same |
| Inference | `aux` (deterministic auxiliary head) for all tables; `released` and `inverse` flow modes with 5 noise draws for the CFM analysis | same |
| Uncertainty | 95 % bootstrap CI over test images (1,000 resamples); mean ± sd over training seeds | same |
| Data split | 70 / 20 / 10, split seed 42 (identical for every variant and every baseline) | same |

**Seed policy.**
* **Core variants:** `full` and the 8 core variants (the stream, fusion, CFM, geomorphological and topography knock-outs) are trained with 3 seeds (0, 1, 2), because the paper's claims rest on them and their differences from `full` must be judged against seed noise.
* **Design-detail variants:** the 10 others are trained once (seed 0, marked † in the tables). They are interpreted only when the difference from `full` exceeds the core variants' seed spread.
* **The seed changes:** weight initialisation, data order and augmentation draws.
* **The seed never changes:** the data split (split seed 42).

**Every run, by variant.**
* The "planned" count for L4S `full` is the current plan: 1 seed. Section 18.1 recommends 3.
* Best epochs are listed per seed, in seed order.

| Variant | Params Bijie | Params L4S | Paper regime, Bijie: seeds done / planned | best epochs (of 150) | train h / run | Paper regime, L4S: seeds done / planned | best epochs (of 200) | train h / run | Pilot, Bijie: seeds | Pilot, L4S: seeds |
|:--|--:|--:|:--:|:--|--:|:--:|:--|--:|:--:|:--:|
| `full` | 5,936,829 | 5,941,533 | 3 / 3 | 145, 110, 111 | 3.7 | 1 / 1 | 57 | 7.4 | 3 | 2 |
| `no_rgb` | 4,563,364 | 4,568,068 | 3 / 3 | 96, 104, 129 | 1.9 | 3 / 3 | 188, 83, 68 | 3.6 | 3 | 2 |
| `no_dem` | 4,565,716 | 4,570,420 | 3 / 3 | 93, 105, 150 | 2.1 | 3 / 3 | 136, 179, 127 | 3.7 | 3 | 2 |
| `no_ctx` | 4,561,012 | 4,561,012 | 3 / 3 | 138, 131, 113 | 2.0 | 3 / 3 | 194, 198, 137 | 3.7 | 3 | 2 |
| `rgb_only` | 3,138,748 | 3,138,748 | 1 / 1 | 101 | 0.9 | 1 / 1 | 171 | 1.7 | 1 | 1 |
| `ctx_only` | 3,141,100 | 3,145,804 | 1 / 1 | 122 | 0.9 | 1 / 1 | 198 | 1.7 | 1 | 1 |
| `info_no_topo` | 5,936,829 | 5,941,533 | 2 / 3 | 133, 127 | 2.3 | 2 / 3 | 193, 175 | 4.2 | 3 | 1 |
| `fusion_mean` | 5,812,828 | 5,817,532 | 3 / 3 | 103, 145, 149 | 2.2 | 3 / 3 | 188, 200, 127 | 3.9 | 3 | 1 |
| `fusion_concat` | 5,910,172 | 5,914,876 | 3 / 3 | 124, 117, 135 | 2.2 | 3 / 3 | 105, 167, 135 | 3.9 | 3 | 1 |
| `fusion_channelgate` | 5,825,373 | 5,830,077 | 1 / 1 | 149 | 1.4 | 1 / 1 | 161 | 2.5 | 1 | 1 |
| `aux_only` | 4,156,578 | 4,161,282 | 3 / 3 | 137, 130, 135 | 1.0 | 3 / 3 | 166, 87, 169 | 1.9 | 3 | 1 |
| `fm_loss_off` | 5,936,829 | 5,941,533 | 1 / 1 | 142 | 0.9 | 1 / 1 | 81 | 1.7 | 1 | 1 |
| `no_geo` | 5,936,829 | 5,941,533 | 3 / 3 | 88, 146, 120 | 2.4 | 3 / 3 | 125, 131, 61 | 3.5 | 3 | 1 |
| `no_vsmooth` | 5,936,829 | 5,941,533 | 1 / 1 | 133 | 1.5 | 1 / 1 | 100 | 4.3 | 0 | 1 |
| `bce_dice` | 5,936,829 | 5,941,533 | 1 / 1 | 58 | 3.0 | 1 / 1 | 86 | 5.1 | 1 | 1 |
| `tversky_sym` | 5,936,829 | 5,941,533 | 1 / 1 | 140 | 2.9 | 1 / 1 | 83 | 5.1 | 1 | 1 |
| `width24` | 2,756,465 | 2,758,817 | 1 / 1 | 149 | 1.8 | 1 / 1 | 155 | 2.9 | 1 | 1 |
| `width64` | 9,198,949 | 9,205,221 | 1 / 1 | 124 | 2.6 | 1 / 1 | 155 | 5.4 | 1 | 1 |
| `no_dem_slope` | 5,934,477 | 5,939,181 | 1 / 1 | 130 | 2.9 | 1 / 1 | 79 | 4.9 | 1 | 1 |

**Totals (finished runs on 2026-12-18).**
* **Paper regime:** 36 runs on Bijie (76 GPU-hours) and 34 on Landslide4Sense (124 GPU-hours).
* **Pilot regime:** 36 runs on Bijie (8 GPU-hours) and 23 on Landslide4Sense (8 GPU-hours).
* All GPU-hours are on a shared GPU.

**Incidents and how they were handled (nothing was silently dropped).**
* **GPU out-of-memory, early in the campaign.** Several paper-regime runs crashed while the 16 GB GPU was shared. They were requeued with a free-memory gate and up to 8 retries.
* **L4S `fusion_mean`, seed 1.** It trained all 200 epochs but crashed in the final test evaluation. Its saved best checkpoint was evaluated with the new `--eval_only` option of `run_variant.py`, so no training was repeated. Final evaluations now wait and retry on out-of-memory (12 tries, 5 minutes apart).
* **`info_no_topo`, seed 2 (Bijie and L4S).** Both crashed in epoch 1 with out-of-memory. They were restarted on 2026-12-18 and were training when this section was written; their rows show 2 of 3 seeds until they finish.
* **Pilot gaps, left as they are:**
  * Bijie `no_vsmooth` was never run in the pilot.
  * L4S `fusion_mean` and `fusion_concat` have one finished pilot seed.
  * L4S `full`, `no_rgb`, `no_dem` and `no_ctx` have two.
* **Landslide4Sense `full` has one seed in the paper regime**, while its core variants have three. Until seeds 1-2 are trained, the L4S ablation differences cannot be judged against the reference model's own seed spread (section 18.1, item 2).

### 19.8 Experimental details: our model on the Sikkim zero-shot test

**What was tested.** The paper-regime TriEncoderCFMNet `full` model:
* trained on Bijie only;
* 3 training seeds (0, 1, 2);
* 5,936,829 parameters, 4-channel context stream;
* 150-epoch budget, best checkpoint by Bijie validation pooled F1.

No weight, statistic or threshold was taken from Sikkim.

**Checkpoints and frozen thresholds.** The threshold of each seed and inference mode is the one chosen on Bijie validation, frozen.

| Training seed | Best Bijie epoch (of 150) | Frozen threshold, aux | Frozen threshold, released | Frozen threshold, inverse | Noise draws (flow modes) | Chips evaluated |
|:--|--:|--:|--:|--:|--:|--:|
| 0 | 145 | 0.075 | 0.925 | 0.02 | 5 | 714 |
| 1 | 110 | 0.425 | 0.375 | 0.325 | 5 | 714 |
| 2 | 111 | 0.02 | 0.15 | 0.01 | 5 | 714 |

**Remarks on these settings.**
* **The frozen thresholds differ widely between seeds** (aux: 0.075, 0.425, 0.02). The Bijie validation F1 curve of this model is flat over a wide threshold range, so the chosen value is unstable from seed to seed.
* **This is why the oracle threshold is reported.** If the frozen threshold were the cause of a poor Sikkim score, the oracle F1 would be much higher than the frozen F1.

**Inputs and pre-processing (identical recipe to Bijie).**

| Stream | Sikkim content | Processing |
|:--|:--|:--|
| RGB | Esri World Imagery Wayback, zoom 17 (about 1.06 m/px); 687 chips from the 2014-12-03 release, 27 from 2015-2019 releases, never older than the landslide's mapping year | 256 x 256 px chip, per-channel min-max to [0, 1] per chip |
| DEM | Copernicus GLO-30 (30 m), sampled bilinearly onto the chip's pixel grid | per-chip min-max; the slope channel is computed inside the network (Sobel), exactly as on Bijie |
| Context | RGB ‖ DEM, 4 channels, same channel order as Bijie | same normalisation |
| Mask (for scoring only) | every Heijenk (2022) polygon with mapping year ≤ imagery year, rasterised | never seen by the model |

**Evaluation procedure.**

| Item | Setting |
|:--|:--|
| Script and outputs | `crossregion/eval_crossregion.py --tag paper --source bijie --variants full --seeds 0,1,2` → `crossregion/crossregion_sikkim_paper_full.json` |
| Inference modes | `aux` (main, deterministic); `released` and `inverse` flow modes: K = 6 Euler steps, 5 noise draws (noise seeds 0-4), confusion counts averaged over the draws |
| Metrics | pooled pixel Accuracy, Precision, Recall, F1, IoU from one confusion matrix per subset; F1 per landslide chip; image sensitivity, specificity (a chip is flagged at ≥ 20 predicted pixels), image AUROC on the maximum probability |
| Uncertainty | 95 % CI from 500 bootstrap resamples of chips per seed; mean ± sd over the 3 training seeds |
| Subsets | all 714; QC subset 532; positives only 238; QC positives only 56 (QC rule fixed before any model was run, log P4-crossregion/02) |
| DEM-off test | the DEM stream is zeroed and the DEM channel of the context is zeroed (the internal slope therefore becomes zero too); same threshold |
| Oracle threshold | best F1 over the same threshold grid on Sikkim; reported only as an upper bound |
| Ablation variants on Sikkim | paper regime: seed 0 of 12 variants evaluated (`crossregion_sikkim_paper_seed0.json`); pilot regime: the 9 core variants × 3 seeds (`crossregion_sikkim_3seed.json`). The remaining paper-regime seeds and variants are evaluated with the same script once all their training runs have finished |
| What is *not* done | no fine-tuning, no Sikkim normalisation statistics, no test-time adaptation, no threshold tuning on Sikkim |
