# The ablation schema: what each split is for and what a convincing paper needs it to show

> **How to cite this document:** `rigor_revision/docs/ABLATION_SCHEMA_RATIONALE.md`.
> Part I (sections 0-7) explains *what* each ablation is, *why* it is in the schema, and *what result a convincing paper needs* (design intent).
> Part II (sections 8-13) explains *what was run*, with which settings and seeds, *what was expected versus what was observed*, the full result tables, the Sikkim test set, and the retrained baselines.
> The dated decisions are in `research_logs.md` (entries P3-ablation/*, P4-crossregion/*); tables are regenerated from the result files by the scripts named in each section.
>
> Contents: 0 Principles · 1 Stream ablations · 2 Fusion ablations · 3 Flow-matching ablations · 4 Loss ablations · 5 Capacity · 6 Non-training experiments · 7 What the schema must say ·
> 8 Run status · 9 Configurations, seeds, hyperparameters (9.5: is the paper regime exactly the manuscript?) · 10 Expected vs observed · 11 Full ablation tables · 12 Sikkim in depth · 13 Retrained baselines: verification, in-domain and Sikkim tables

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
| LinkNet | 0 | - | running | | - | | | | |
| DeepLabV3+ (repo: DeepLabV3-R50) | 0 | 0.927 | running | | 0.899 | | | | |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 0 | 0.830-0.855 (6 rows) | running | | 0.798-0.825 | | | | |
| Dual-Stream UNet | 0 | 0.875 | running | | 0.843 | | | | |
| Dual-Stream Gated (DiGATe) | 0 | 0.897 | running | | 0.869 | | | | |
| **TriEncoderCFMNet full, retrained (paper regime)** | 0 | 0.817 | running | | 0.789 | | | | |

### 13.1 Verification on Landslide4Sense: manuscript metric (best-epoch validation, per-image mean, threshold 0.5)

| Baseline | seeds | manuscript val F1 | retrained val F1 | diff | manuscript val IoU | retrained val IoU | retrained P / R | best epoch | verdict |
|:--|--:|:--|:--|--:|:--|:--|:--|:--|:--|
| UNet | 0 | 0.680 | running | | 0.611 | | | | |
| LinkNet | 0 | 0.431 | running | | 0.359 | | | | |
| DeepLabV3+ (repo: DeepLabV3-R50) | 0 | 0.710 | running | | 0.636 | | | | |
| Transformer-UNet stand-in (=TransUNet/ShapeFormer/RMAU-Net/DEP-UNet/EMR-HRNet/GMNet) | 0 | 0.603-0.632 (6 rows) | running | | 0.535-0.560 | | | | |
| Dual-Stream UNet | 0 | 0.656 | running | | 0.581 | | | | |
| Dual-Stream Gated (DiGATe) | 0 | 0.710 | running | | 0.634 | | | | |
| **TriEncoderCFMNet full, retrained (paper regime)** | 0 | 0.705 | running | | 0.632 | | | | |

### 13.2 Bijie held-out test: pooled metrics, threshold frozen from val

| Model | seeds | Accuracy | Precision | Recall | F1 | IoU |
|:--|--:|:--|:--|:--|:--|:--|
| UNet | 0 | running | | | | |
| LinkNet | 0 | running | | | | |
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
| LinkNet | 0 | running | | | | |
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
| LinkNet | 0 | running | | | | |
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
| LinkNet | 0 | running | | | | | | | |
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
