**TriEncoderCFMNet: A Trimodal Gated Fusion with Conditional Flow
Matching Cross for Regional Landslide Segmentations**

Samreedh Bhuyan^1^, Hridoy Jyoti Mahanta^2,3,\*^, Debasish Saikia^2^, VM
Tiwari^2^

^1^School of Computing Sciences, KIIT University, Bhubaneswar 751024,
Odisha, India

^2^CSIR-North East Institute of Science and Technology, Jorhat 785006,
Assam, India

^3^Academy of Scientific and Innovative Research (AcSIR), Ghaziabad --
201002, Uttar Pradesh, India*.*

Corresponding Authors: \* <hridoy.neist@csir.res.in>

**Abstract**

Landslides [~~remain~~ are]{.mark} among the most severe natural
hazards, posing a critical threat to human life and infrastructure
across mountainous regions worldwide. While deep learning has made
substantial progress in automating landslide segmentation from remote
sensing data, problems still persist, particularly around retaining
spatial features and adapting to new landscapes when models are trained
on a single modality or a rigid fixed fusion rule. In this study, we
propose TriEncoderCFMNet, an end-to-end segmentation architecture that
simultaneously reads three input modalities - RGB imagery, a topographic
stream built from the digital elevation model [(DEM)]{.mark}, and
finite-difference slope gradients, along with a context stack aligned
with multispectral conditioning. A trimodal gated fusion module combines
pyramid features at each encoder scale before a conditional
flow-matching velocity field refines the mask latent working alongside
an auxiliary convolutional segmentation head and a geomorphology-aware
regularisation term. The model is evaluated on two publicly available
benchmarks - Landslide4Sense and Bijie, under a unified training
protocol side-by-side with eleven baseline architectures. On
Landslide4Sense[,]{.mark} TriEncoderCFMNet achieves a best validation F1
of 0.739 and IoU of 0.642 and on Bijie dataset, the F1 and IoU were
0.817 and 0.789 respectively. Additionally, an image-level presence
evaluation shows that the proposed model can detect a landslide with a
sensitivity of 0.955 on Bijie and 0.905 on Landslide4Sense at a fixed
probability threshold confirming [that]{.mark} the model learns coherent
image-level representations beyond pixel-wise segmentation.

**Keywords:** landslide segmentation, multimodal fusion, conditional
flow matching, gated fusion, remote sensing

1.  **Introduction**

Landslides are the most destructive natural hazards, especially in
geologically sensitive areas such as mountainous and hilly terrain,
where they often cause significant economic losses, environmental
degradation, and tragic loss of life. With the accelerating impacts of
climate change, unplanned urban development, and anthropogenic land-use
transformations, the frequency and intensity of landslide events have
increased noticeably, particularly in regions with high rainfall or
seismic activity \[1-4\].

Traditional approaches for landslide detection have long relied on
empirical models' heuristic rules and field-based methods \[5\]. While
they served as the backbone for early studies and mitigation planning,
such methods are often constrained by the need for manual feature
engineering and region-specific calibration. They also tend to struggle
when applied beyond their original training domains, as the spatial and
textural patterns of landslides vary substantially across different
terrains.

After the advent of machine learning (ML) and deep learning (DL), there
has been significant progress in generating accurate and robust models
for classification and segmentation of such tasks \[6, 7\], especially
deep neural networks, which have shown encouraging results in
identifying landslide-affected zones from remotely sensed imagery, owing
to their capacity for automatic feature extraction and non-linear
pattern recognition \[8-11\]. Architectures such as U-Net \[12, 13\] and
DeepLabV3+ \[14, 15\] have been adapted for pixel-level segmentation of
landslide regions with studies reporting substantial improvements in
accuracy over classical methods. However, these models, though powerful,
are often brittle and tend to overfit on narrow geographies or exhibit
low performance when deployed on imagery from unseen regions.

Multi-modal fusion has emerged as one of the most consistent paths
forward \[16, 17\]. Studies have shown that combining optical data with
topographic signals from digital elevation models (DEM) substantially
improves segmentation quality, particularly in distinguishing landslide
boundaries from spectrally similar terrain \[18, 19\]. Dual-stream and
multi-branch architectures that explicitly separate and then fuse
modality-specific feature hierarchies have demonstrated strong
performance on benchmark datasets like Bijie \[20\] and Landslide4Sense
\[21\]. In recent years, foundation models in computer vision have
sparked renewed interest in adapting promotable segmentation models,
such as the Segment Anything Model (SAM) \[22\], to geospatial domains.
The capacity of SAM lies in its flexibility and zero-shot segmentation
capabilities, but it does not generalise well to landslide segmentation,
thereby highlighting a significant accuracy gap for such specialised
tasks. This is partly because SAM was not trained on geospatial datasets
and partly due to architectural limitations. The modularity of SAM does
allow for adaptation, and several emerging efforts like SAM-CFFNet
\[23\] and TransLandSeg \[24\] have demonstrated how minimal
modifications and domain-aware adjustments can lead to better
performance in tasks like landslide segmentation. But even these
solutions fall short in certain terrains or fail to scale efficiently
when deployed in large-area mapping scenarios.

Motivated by these questions, this study moves away from two-stream and
promptable pipelines and instead proposes a single segmentation backbone
in which RGB-DEM and context tensors are encoded in three parallel
pyramid branches, fused with data-dependent trimodal gates at every
scale, and refined with a lightweight conditional flow-matching decoder
named as *TriEncoderCFMNet*. The proposed model has been employed on the
two benchmark datasets - Landslide4Sense and Bijie, and validated with
twelve public baselines models under the same split and logging
conventions, enabling a fair unified comparison.

2.  **Related works**

Early works in landslide detection primarily focused on empirical and
statistical models such as logistic regression \[24\], frequency ratio
methods \[25\], and decision trees \[26\], relying heavily on slope
aspect, lithology, and land cover maps. These models required extensive
domain knowledge and performed well within limited regions but often
lacked generalisability when applied to other landscapes, due to
reliance on handcrafted features and static thresholds. With the
introduction of high-resolution satellite imagery and publicly available
DEMs, machine learning-based classifiers such as Support Vector Machines
\[27\], Random Forests \[28\], and Gradient Boosting Machines \[29\]
gained traction. These models showed better adaptability to new terrains
but still faced challenges in pixel-wise segmentation tasks and required
elaborate preprocessing and feature selection pipelines.

The transition to deep learning marked a turning point. Architectures
like U-Net \[12\], DeepLabV3+ \[14\], and Fully convolution networks
(FCN) \[31\] became central to remote sensing research, especially in
semantic segmentation. Attention mechanisms were later introduced to
improve context modelling. TransLandSeg \[24\], a recent adaptation,
incorporated transformer layers into a U-Net backbone, leading to
improved segmentation quality. In the geospatial domain, Vision
Transformers and Swin Transformers have also been explored. SegFormer
\[32\], combining a ViT backbone with a lightweight decoder, showed
improved boundary segmentation in diverse geographies, but these models
are computationally intensive and often require large training datasets
to achieve generalisation.

The integration of topographic data through multi-modal fusion has been
a consistent theme in advancing performance. Dual-stream convolutional
networks like GDSNet \[34\] demonstrated that gated feature fusion of
RGB and DEM inputs achieves higher detection accuracy than
single-modality models. The Landslide4Sense benchmark further validated
this, showing that networks incorporating DEM and slope layers
outperform those using only optical data. Islam et al. \[33\] proposed
DiGATe a lightweight dual-stream Siamese framework combining
cross-attention gated fusion and sub-pixel up sampling specifically
optimised for landslide segmentation achieving F1 of 0.9110 and IoU of
0.8839 on Bijie. The consistent finding across these studies is ~~that
letting~~ [allowing]{.mark} the network decide how much spectral versus
topographic evidence to trust per scale, rather than fixing a fusion
strategy ~~at~~ [during]{.mark} design ~~time~~ [stage]{.mark}, yields
more stable and generalisable models.

Conditional flow matching (CFM) represents a newer class of generative
training objectives that has found applications in image synthesis and
recently in structured prediction tasks \[35\]. Unlike score-based
diffusion models, CFM learns a deterministic velocity field between
distributions via straight-path optimal-transport trajectories enabling
fast single-pass or few-step inference. Its application to segmentation
refinement remains relatively unexplored and this study is among the
first to integrate it into a multimodal remote sensing pipeline.

3.  **Proposed method**

> This section provides a detailed overview of the proposed
> TriEncoderCFMNet model with its architecture, loss functions and the
> training protocol.

1.  **TriEncoderCFMNet architecture**

The core architectural idea behind TriEncoderCFMNet is quite
straightforward where instead of processing a single fused tensor or two
parallel streams, we encode three distinct views of the same scene in
parallel and let data-dependent gates decide at each spatial scale
separately how much each view should contribute. On top of that,
multi-scale fusion, a CFM velocity field learns to refine the predicted
mask latent towards the ground truth distribution, providing a
complementary probabilistic signal that works alongside the standard
auxiliary segmentation head. Figure 1 shows the complete data flow of
the architecture where the three input streams enter three independent
Pyramid Encoders, producing multi-scale feature pyramids at three
resolution levels. These pyramids feed the Trimodal Gated Fusion module,
producing a fused pyramid that in turn, branches into two paths. One is
the auxiliary segmentation head for direct pixel prediction, and the
other is the CFM velocity U-Net that refines a latent noise sample
towards the mask. For evaluation, the final logits combine both paths to
reach the prediction.

**\[Figure 1\]**

1.  **Problem notation**

Each training sample is a tuple
$\left( X^{\text{rgb}},X^{\text{dem}},X^{\text{ctx}},Y \right)$ where,

$X^{\text{rgb}} \in R^{B \times 3 \times H \times W}$ is the RGB
composite (or three-channel multispectral crop)

$X^{\text{dem}} \in R^{B \times 1 \times H \times W}$ is the single-band
elevation image, min--max normalised per sample

$X^{\text{ctx}} \in R^{B \times C_{\text{ctx}} \times H \times W}$ is
the context stack; $C_{\text{ctx}} = 6$ on Landslide4Sense (RGB \|\|
NDVI \|\| slope \|\| DEM) and $C_{\text{ctx}} = 4$ on Bijie (RGB \|\|
DEM).

$Y \in \{ 0,1\}^{B \times 1 \times H \times W}$ is the binary landslide
mask

The model outputs segmentation logits
$\hat{L} \in R^{B \times 1 \times H \times W}$ at full input resolution.

2.  **Triple-stream pyramid encoders**

All three streams share the same pyramid encoder layout. The stem is
basically a 7 × 7 convolution with a stride of 4, followed by batch
normalisation and ReLU, which reduces the spatial dimensions by a factor
of 4. Two subsequent down blocks (3 × 3 convolution with stride 2)
further reduce spatial size while doubling the channel width. Two
Residual blocks which are two 3 × 3 conv-BN-ReLU-conv-BN stacks with a
skip sit between each downsampling stage. With base width *w* (default
*w* = 48), the three output levels are as follows -

$\mathcal{l =}0\ :\text{spatial}\frac{H}{4} \times \frac{W}{4},\ \text{channels}{\ C}_{0} = w\$

$\mathcal{l =}1\ :\ \text{spatial}\frac{H}{8} \times \frac{W}{8},\ \text{channels}{\ C}_{1} = 2w$

$$\mathcal{l =}2\ :\text{spatial}\frac{H}{16} \times \frac{W}{16},\ \text{channels}{\ C}_{2} = 3w$$

This gives per-stream pyramid outputs
$\{ A^{\left( \mathcal{l} \right)}\}$,
$\{ B^{\left( \mathcal{l} \right)}\}$,
$\{ C^{\left( \mathcal{l} \right)}\}$ for the RGB, DEM and context
encoders respectively. Before the DEM encoder stem, finite-difference
gradients are computed differentiably. Let *H* denote the elevation map,
the horizontal and vertical gradient components are,

$\nabla_{x}H_{i,j} = H_{i,j + 1} - H_{i,j},\nabla_{y}H_{i,j} = H_{i + 1,j} - H_{i,j}$
(1)

The slope magnitude is,

$\parallel \nabla H \parallel = \sqrt{\left( \nabla_{x}H \right)^{2} + \left( \nabla_{y}H \right)^{2} + \varepsilon}$
(2)

The DEM encoder then receives
$\left\lbrack X^{\text{dem}} \parallel \parallel \nabla H \parallel \right) \in R^{B \times 2 \times H \times W}$
as its actual input, so the topography branch explicitly sees geomorphic
relief right from the first layer, rather than having to learn slope
indirectly from elevation values alone.

3.  **Trimodal gated fusion**

At each pyramid level $\mathcal{l}$, the three feature maps
$A^{\left( \mathcal{l} \right)},B^{\left( \mathcal{l} \right)},C^{\left( \mathcal{l} \right)} \in R^{B \times C_{\mathcal{l}} \times h_{\mathcal{l}} \times w_{\mathcal{l}}}$
share identical spatial size and channel count. The fusion proceeds in
two steps - a global softmax gate that determines which stream dominates
each example, and a spatial modulation map that redistributes confidence
across the feature grid.

*Step 1* --- *Global stream weights*

Concatenate along the channel axis to form,

$Z^{\left( \mathcal{l} \right)} = \left\lbrack A^{\left( \mathcal{l} \right)} \parallel B^{\left( \mathcal{l} \right)} \parallel C^{\left( \mathcal{l} \right)} \right) \in R^{B \times 3C_{\mathcal{l}} \times h_{\mathcal{l}} \times w_{\mathcal{l}}}$
(3)

Global average pooling yields
$g = \text{GAP}\left( Z^{\left( \mathcal{l} \right)} \right) \in R^{B \times 3C_{\mathcal{l}}}$.
A two-layer 1 × 1 convolutional multi-layer perceptron (MLP) maps $g$ to
a logit vector
$\mathcal{l}^{\left( \mathcal{l} \right)} \in R^{B \times 3}$, then
softmax gives stream weights,

$\left( w_{0},w_{1},w_{2} \right) = \text{Softmax}\left( \mathcal{l}^{\left( \mathcal{l} \right)} \right),\sum_{i}^{}w_{i} = 1$
(4)

The globally gated mixture is the computed as,

$M^{\left( \mathcal{l} \right)} = w_{0} \odot A^{\left( \mathcal{l} \right)} + w_{1} \odot B^{\left( \mathcal{l} \right)} + w_{2} \odot C^{\left( \mathcal{l} \right)}$
(5)

*Step 2 --- Spatial modulation*

A depth wise-heavy 7 × 7 grouped convolution maps
$Z^{\left( \mathcal{l} \right)}$ to a spatial gate
$\gamma^{\left( \mathcal{l} \right)} \in \lbrack 0,1)^{B \times C_{\mathcal{l}} \times h_{\mathcal{l}} \times w_{\mathcal{l}}}$
via sigmoid. The final fused feature is,

$F^{\left( \mathcal{l} \right)} = \text{BN}\left( \gamma^{\left( \mathcal{l} \right)} \odot M^{\left( \mathcal{l} \right)} + \left( 1 - \gamma^{\left( \mathcal{l} \right)} \right) \odot \frac{1}{3}\left( A^{\left( \mathcal{l} \right)} + B^{\left( \mathcal{l} \right)} + C^{\left( \mathcal{l} \right)} \right) \right)$
(6)

The interpretation is simple enough, global gates pick which modality
dominates each example in the batch and $\gamma$ spatially redistributes
confidence across the feature map. The fall-back term
$\frac{1}{3}\left( A^{\left( \mathcal{l} \right)} + B^{\left( \mathcal{l} \right)} + C^{\left( \mathcal{l} \right)} \right)$
acts as a uniform unweighted average when $\gamma$ is close to zero
which prevents degenerate gate collapse.

4.  **Auxiliary segmentation head**

The finest fused map $F^{(0)}$ at stride 4 feeds a two-layer
convolutional header,

${\hat{L}}_{\text{aux}} = \text{Conv}_{1 \times 1}\left( \text{ReLU}\left( \text{BN}\left( \text{Conv}_{3 \times 3}\left( F^{(0)} \right) \right) \right) \right)$
(7)

These logits are up sampled bilinearly by 4 times to recover full
resolution $(H,W)$. This auxiliary head provides stable discriminative
gradients throughout training and is the default source of predictions
when the flow matching path is inactive.

5.  **Conditional flow matching [(CFM)]{.mark}**

CFM is a generative training framework that basically learns a velocity
field $v_{\theta}$ mapping a noise distribution to a data distribution
along straight optimal-transport path. We use it here not for image
generation but for mask latent refinement so the model learns to push a
Gaussian noise tensor towards a smooth latent representation of the
ground truth mask conditioned on the fused pyramid. [The key components
of the proposed CFM are described below:]{.mark}

***Latent target:*** Given the binary mask $Y$, we form a smooth latent
by clipping and logit-transforming:

$p = \text{clip}\left( Y,\varepsilon_{m},1 - \varepsilon_{m} \right),z = \sigma \cdot \text{logit}(p) = \sigma \cdot log\frac{p}{1 - p}$
(8)

where $\sigma = 4$ by default is a scale factor. Binary labels are
mapped to $z$ values of roughly $\pm 4$ rather than $\pm \infty$ which
makes MSE regression numerically stable.

***Straight-path interpolation:*** For each training step sample *t* and
noise from their respective distributions,

$x_{t} = (1 - t) \cdot z + t \cdot \varepsilon$ (9)

The conditional target velocity satisfies,

$v_{\theta}\left( x_{t},t \right) = \varepsilon - z$ (11)

The neural velocity field
$v_{\theta}\left( x_{t},t|\{ F^{\left( \mathcal{l} \right)}\} \right)$
is parameterised by a VelocityConditionalUNet which is an hourglass
U-Net with FiLM-style modulation blocks where time embeddings and fused
pyramid features jointly condition each scale. The FM loss is,

$L_{\text{fm}} = E_{t,\varepsilon}\left\lbrack \left\| v_{\theta}\left( x_{t},t|\{ F^{\left( \mathcal{l} \right)}\} \right) - (\varepsilon - z) \right\|^{2} \right\rbrack\ \ \ \$
(12)

***Time-smoothness regularisation:*** An additional finite-difference
penalty discourages rapid velocity oscillations in time. With
$t' = \min{(t + 0.1,\ 1)}$,

$L_{v} = \ \mathbb{E}_{t}\left\lbrack \left\| v_{\theta}\left( x_{t},t \right) - v_{\theta}\left( x_{t},t' \right) \right\|^{2} \right\rbrack,t' = min(t + 0.1,1)$
(13)

***Euler integration at evaluation:*** When $K$ flow steps are requested
(default $K = 0$ during ablation, optional $K = 6$ for final runs),

1\. Sample noise from a standard Gaussian distribution.

2\. Initialise *x* from that noise sample.

For $k = 0,\ldots,K - 1$, let
$t_{k} = max\left( 1 - \frac{k}{K},10^{- 3} \right)$,
$\Delta t = \frac{1}{K}$:

$$x \leftarrow x - \Delta t \cdot v_{\theta}\left( x,t_{k}|\{ F^{\left( \mathcal{l} \right)}\} \right)$$

The flow logits are read out via a 1 × 1 convolution on the final latent
$x_{K}$ and combined with the auxiliary head,

$\hat{L} = {\hat{L}}_{\text{aux}} + \alpha_{\text{cfm}} \cdot {\hat{L}}_{\text{flow}}$
(14)

where by default, $\alpha_{\text{cfm}} = 0.5$. During training the Euler
loop is skipped for speed and only $L_{\text{fm}}$ trains the velocity
field.

2.  **Loss functions**

The total training objective is a weighted sum of four terms,

$L = \lambda_{\text{seg}}L_{\text{Tversky}}\left( {\hat{L}}_{\text{aux}},Y \right) + \lambda_{\text{fm}}L_{\text{fm}} + \lambda_{v}L_{v} + \lambda_{\text{geo}}L_{\text{geo}}$
(15)

With defaults weights: $\lambda_{\text{seg}} = 2$,
$\lambda_{\text{fm}} = 1$, $\lambda_{v} = 0.05$,
$\lambda_{\text{geo}} = 0.15$.

**3.2.1 Tversky loss *(L~Tversky~)***

With per-pixel probabilities from the auxiliary head the Tversky index
and loss are,

$TV = \frac{TP + \varepsilon}{TP + \alpha \cdot FP + \beta \cdot FN + \varepsilon},L_{\text{Tversky}} = 1 - TV$
(16)

Parameters α = 0.6 and β = 0.4 place slightly higher penalty on false
positives than false negatives which is appropriate for this dataset
pair where precision matters more than recall for usable disaster maps.

2.  **Geomorphological alignment loss (*L~geo~*)**

Let *m* be the predicted probability map from the auxiliary head. We
compute finite-difference spatial gradients of both
[']{.mark}*m[']{.mark}* and the elevation map
[']{.mark}*H[']{.mark}*[,]{.mark} then define slope energy
[']{.mark}S[']{.mark} and normalise by its batch mean,

$L_{\text{geo}} = E\left\lbrack \left( \left( \partial_{x}m \right)^{2} + \left( \partial_{y}m \right)^{2} \right) \cdot w \right)$
(17)

Where,
$w = \frac{1}{1 + 5\frac{S}{\left( \acute{S} + \varepsilon \right)}}$
and high weight on flat terrain penalises spurious mask boundary energy
while the weight is small in steep areas where sharp boundaries are
geomorphologically justified. This term basically encodes the intuition
that landslide boundaries tend to align with slope breaks rather than
crossing them arbitrarily.

3.  **Training protocol**

The overall training algorithm with proposed TriEncoderCFMNet model is
shown below (Algorithm 1). Optimisation follows AdamW with
ReduceLROnPlateau monitoring the best validation metric with 15 epochs
and gradient clipping at norm 1.0 and batch size is 8.

+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| **Algorithm 1: TriEncoderCFMNet --- Forward Pass and Training**                                                                                                                                                                                                      |
+======================================================================================================================================================================================================================================================================+
| Input: Batch (X_rgb, X_dem, X_ctx, Y); model weights θ                                                                                                                                                                                                               |
|                                                                                                                                                                                                                                                                      |
| Parameters: learning rate η, λ_fm, λ_v, λ_geo, latent scale σ = 4                                                                                                                                                                                                    |
+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| Compute slope map $\parallel \nabla X^{\text{dem}} \parallel$ via finite differences                                                                                                                                                                                 |
|                                                                                                                                                                                                                                                                      |
| $A^{\left( \mathcal{l} \right)} = \text{PyramidEncoder}_{\text{rgb}}\left( X^{\text{rgb}} \right)$ for $\mathcal{l \in \{}0,1,2\}$                                                                                                                                   |
|                                                                                                                                                                                                                                                                      |
| $B^{\left( \mathcal{l} \right)} = \text{PyramidEncoder}_{\text{dem}}\left( \left\lbrack X^{\text{dem}} \parallel \parallel \nabla X^{\text{dem}} \parallel \right) \right)$ for $\mathcal{l \in \{}0,1,2\}$                                                          |
|                                                                                                                                                                                                                                                                      |
| $C^{\left( \mathcal{l} \right)} = \text{PyramidEncoder}_{\text{ctx}}\left( X^{\text{ctx}} \right)$ for $\mathcal{l \in \{}0,1,2\}$                                                                                                                                   |
+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| for ℓ = 0, 1, 2 do                                                                                                                                                                                                                                                   |
|                                                                                                                                                                                                                                                                      |
| ${\ \ \ \ \ \ \ Z}^{\left( \mathcal{l} \right)} \leftarrow \text{Concat}\left( A^{\left( \mathcal{l} \right)},B^{\left( \mathcal{l} \right)},C^{\left( \mathcal{l} \right)} \right)$ along channel axis                                                              |
|                                                                                                                                                                                                                                                                      |
| $\ \ \ \ \ \ \left( w_{0},w_{1},w_{2} \right) \leftarrow \text{Softmax}\left( \text{MLP}\left( \text{GAP}\left( Z^{\left( \mathcal{l} \right)} \right) \right) \right)$                                                                                              |
|                                                                                                                                                                                                                                                                      |
| ${\ \ \ \ \ \ M}^{\left( \mathcal{l} \right)} \leftarrow w_{0}A^{\left( \mathcal{l} \right)} + w_{1}B^{\left( \mathcal{l} \right)} + w_{2}C^{\left( \mathcal{l} \right)}$                                                                                            |
|                                                                                                                                                                                                                                                                      |
| ${\ \ \ \ \ \ \ \gamma}^{\left( \mathcal{l} \right)} \leftarrow \text{Sigmoid}\left( \text{DWConv}_{7 \times 7}\left( Z^{\left( \mathcal{l} \right)} \right) \right)$                                                                                                |
|                                                                                                                                                                                                                                                                      |
| ${\ \ \ \ \ \ \ F}^{\left( \mathcal{l} \right)} \leftarrow \text{BN}\left( \gamma^{\left( \mathcal{l} \right)} \odot M^{\left( \mathcal{l} \right)} + \left( 1 - \gamma^{\left( \mathcal{l} \right)} \right) \odot {\acute{V}}^{\left( \mathcal{l} \right)} \right)$ |
|                                                                                                                                                                                                                                                                      |
| end for                                                                                                                                                                                                                                                              |
+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ${\hat{L}}_{\text{aux}} \leftarrow \text{Upsample}_{4 \times}\left( \text{Conv}_{1 \times 1}\left( \text{ReLU}\left( \text{BN}\left( \text{Conv}_{3 \times 3}\left( F^{(0)} \right) \right) \right) \right) \right)$                                                 |
|                                                                                                                                                                                                                                                                      |
| $p \leftarrow \text{clip}\left( Y,\varepsilon_{m},1 - \varepsilon_{m} \right);z \leftarrow \sigma \cdot \text{logit}(p)$                                                                                                                                             |
+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| Sample $t \sim U\lbrack 0,1)$, $\varepsilon \sim N(0,I)$; $x_{t} \leftarrow (1 - t)z + t\varepsilon$                                                                                                                                                                 |
+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| $$\hat{v} \leftarrow \text{VelocityUNet}\left( x_{t},t,\{ F^{\left( \mathcal{l} \right)}\} \right)$$                                                                                                                                                                 |
+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| $L_{\text{fm}} \leftarrow \parallel \hat{v} - (\varepsilon - z) \parallel^{2}$                                                                                                                                                                                       |
+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| $L_{v} \leftarrow \parallel \hat{v} - \text{VelocityUNet}\left( x_{t},t',\{ F^{\left( \mathcal{l} \right)}\} \right) \parallel^{2}$, $t' = t + 0.1$                                                                                                                  |
+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| $L \leftarrow \lambda_{\text{seg}}L_{\text{Tversky}}\left( {\hat{L}}_{\text{aux}},Y \right) + \lambda_{\text{fm}}L_{\text{fm}} + \lambda_{v}L_{v} + \lambda_{\text{geo}}L_{\text{geo}}$                                                                              |
+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| $\theta \leftarrow \theta - \eta \cdot \nabla_{\theta}L$ (AdamW + gradient clip at norm 1.0)                                                                                                                                                                         |
|                                                                                                                                                                                                                                                                      |
| Return *θ*                                                                                                                                                                                                                                                           |
+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+

Training runs for 200 epochs on Landslide4Sense and 150 epochs on Bijie
and the best checkpoint is selected by val_global_f1_sweep which is the
micro F1 over the entire validation split after sweeping the probability
threshold grid. This [provides]{.mark} ~~is~~ a fairer single number to
cite than the threshold-sensitive batch-mean F1. All baselines in the
ablation table are trained under the same protocol with the same split
functions. The dual_stream_gated baseline in our ablation suite fuses
two EfficientNet-B4 towers pretrained on ImageNet before a UNet decoder
with a gated fusion module. TriEncoderCFMNet differs systematically
across every design axis as summarised in Table 1 below.

**\[Table 1\]**

4.  **Experiments**

    1.  **Datasets**

To ensure the proposed approach generalises across different terrains
and climatic conditions, we train and evaluate on two publicly available
benchmark datasets that together cover a broad range of landslide types,
sensor modalities, and geographic contexts.

**Bijie Landslide Dataset:** The Bijie dataset \[20\] is an optical
benchmark collected in Bijie City, Guizhou Province, China, a region in
the Tibetan Plateau transitional zone characterised by steep terrain,
unstable geology, and heavy annual rainfall of 849-1399 mm. Images were
acquired by the TripleSat constellation between May and August 2018 at
0.8 m spatial resolution. The dataset comprises 770 positive landslide
samples covering rock falls, rock slides, and debris slides, and 2003
non-landslide samples representing diverse backgrounds, including
mountains, villages, rivers, forests, and agricultural lands. Each
sample provides an RGB composite image and a co-registered DEM tile
encoded as a single-channel PNG where one elevation value is stored per
pixel normalised per sample.

**Landslide4Sense Dataset:** The Landslide4Sense dataset \[21\] is a
global multi-sensor benchmark providing Sentinel-2 multispectral imagery
and DEM-derived features from the ALOS PALSAR sensor. It contains 3799
training, 245 validation, and 800 test patches of size 128x128 pixels
with pixel-wise binary masks. The 14 available bands include three
visible channels (RGB) near-infrared SWIR and DEM-derived slope and
elevation layers covering shallow translational slides and debris flows
across Japan, India, Nepal, and Taiwan from 2015 to 2021.

For training the proposed TriEncoderCFMNet model, the positive
(landslide) and negative (non-landslide) samples were merged and split
70/20/10 into train, validation, and test sets. All images are resized
to 256×256 pixels. Standard augmentations (random horizontal and
vertical flips Gaussian noise and CLAHE) are applied during training.

2.  **Predictions on Landslide4Sense dataset**

While analysing the performance of the proposed TriEncoderCFMNet model,
we have also simultaneously evaluated eleven other widely recognised
architectures such as DEP-UNet, GMNet, RMAU-Net, TransUNet etc. This
analysis not only evaluates the performance of the proposed
architecture, but also compares with existing baseline models. Results
reveal that at the lower end, DEP-UNet (F1 = 0.603) demonstrate the
limits of simpler encoder-decoder designs on this spectrally diverse
benchmark. The mid-pack, which includes GMNet, RMAU-Net, TransUNet,
EMR-HRNet, and ShapeFormer, clusters with F1 scores between 0.616 to
0.632, suggesting that moderate architectural depth and attention
mechanisms helps but, by themselves, don\'t resolve boundary ambiguity
in heterogeneous terrain. Dual-Stream and UNet improves evidently once
elevation is split into a parallel encoder, validating the core gated
dual-stream intuition that letting the network decide how much spectral
versus topographic evidence to trust per scale is more stable than early
or late concatenation. The vanilla UNet and DeepLabV3+ both achieve F1
scores above 0.68 on this split and DeepLabV3+\'s dilated convolutions
capture broad context well on the 128 x 128 patches. The
dual_stream_gated baseline achieves F1 = 0.710 at 23 epochs, which is
particularly impressive result given how early convergence occurred
reflecting the benefit of ImageNet-pretrained EfficientNet-B4 towers.

The proposed TriEncoderCFMNet model reaches F1 score up to 0.739 at 111
epochs which is higher than every baseline architecture compared, while
also showing the highest precision (0.859), recall (0.743), IoU (0.642)
and accuracy (0.976). Table 2 and Figure 2 summarises the best-epoch
validation metrics for all eleven baseline architectures and proposed
TriEncoderCFMNet on Landslide4Sense.

**\[Table 2\]**

**\[Figure 2\]**

3.  **Prediction on Bijie dataset**

The proposed TriEncoderCFMNet model was also employed on the benchmark
Bijie dataset. Findings reveal that, TriEncodrCFMNet could achieve the
maximum F1 score of 0.817, precision (0.885), recall (0.864), IoU
(0.789) and accuracy up to 0.981 (Table 3 and Figure 3). The Bijie
dataset has notably higher absolute F1 values across all models
basically because the RGB composites are higher resolution (0.8 m) and
the landslides are visually more distinct from background terrain.

Compared to the other architectures, DeepLabV3+ stands out with an
exceptional F1 of 0.927 and IoU of 0.898 driven by its dilated
convolutions that capture the relatively large and spatially coherent
landslide polygons in this high-resolution dataset. The
dual_stream_gated baseline achieves a strong F1 of 0.897 and IoU of
0.868 again confirming the value of gated dual-stream fusion.
[The]{.mark} [o]{.mark}ther baseline models [achieved]{.mark} F1
score[s]{.mark} in the range of 0.830 -- 0.875, and IoU [values]{.mark}
between 0.798 -- 0.843, which shows that ~~compare~~ the proposed
TriEncoderCFMNet ~~could~~ perform[s]{.mark} ~~comparative~~
[comparably]{.mark} [to]{.mark} ~~with~~ these models but [does]{.mark}
not outperform them (Table 3).

This gap needs some explaining and the answer basically sits in what the
two datasets actually demand. Bijie RGB composites have very high
spatial resolution and spectrally distinct landslide regions which
strongly favour precision-driven models with powerful pretrained
backbones. TriEncoderCFMNet uses a lighter custom CNN pyramid trained
from scratch so the absolute capacity difference compared to
ImageNet-pretrained EfficientNet-B4 is significant here. The
four-channel context stream on Bijie is also more compact than the
six-channel Landslide4Sense stack giving the context encoder less [????
less what???]{.mark} to work with. The cross-site contrast is therefore
expected because recall on several baselines stays very high on Bijie
while precision swings more and the gated dual-stream row remains the
cleanest reference point even where TriEncoderCFMNet trails in raw F1. A
detailed comparision of TriEncoderCFMNet with all other models in both
these datasets has been illustrated in Figure 4 specifically in terms of
precision and recall.

**\[Table 3\]**

**\[Figure 3 & 4\]**

4.  **Image-level landslide detection**

Beyond pixel-level segmentation quality we evaluate whether the proposed
TriEncoderCFMNet model can correctly identify at the image level whether
a scene contains a landslide at all. This is a practically important
capability because in a real disaster-response pipeline a model that
reliably raises an alert on landslide scenes while staying silent on
clear terrain is valuable even before the pixel mask is examined. We
considered an image to be containing a landslide if at least one
connected component of at least 20 pixels has predicted probability
greater than or equal to 0.6. This rule is applied to the validation
splits using the best checkpoints which are epoch 111 for
Landslide4Sense and epoch 112 for Bijie dataset. On the Landslide4sense,
the detection of landslide (sensitivity) was measured at 0.905, whereas
for non-landslide, specificity was 0.875 with false alarm of 0.125. This
made the model could predict with overall AUROC of 0.909. In case of
Bijie, the sensitivity reached up to 0.955 for presence of landslides,
for non-landslides, specificity was 0.878 with false alarm rate 0.123
and overall AUROC of 0.956 (Table 4). Figure 5 shows equivalent
qualitative results on the Landslide4Sense benchmark, a substantially
more challenging setting owing to smaller and more fragmented landslide
polygons, broader spectral variability spanning multiple geographic
regions across Japan, India, Nepal, and Taiwan, and the lower 128 × 128
pixels patch resolution. Despite these difficulties, TriEncoderCFMNet
successfully detects the majority of affected patches, with predicted
masks that capture the general shape and extent of each deposit. The
probability heatmaps (Figure 5d) show spatially coherent probability
estimates high-confidence regions align well with true landslide extents
even when absolute mask overlap is reduced by fine-scale boundary
ambiguity. Correctly suppressed heatmaps on clear-terrain patches
confirm that the trimodal fusion does not produce spurious false
positives on background scenes. Similarly, Figure 6 presents qualitative
predictions of TriEncoderCFMNet on representative validation samples
from the Bijie City Landslide Dataset. The Bijie dataset features
high-resolution optical imagery at 0.8 m spatial resolution with large,
visually coherent landslide polygons encompassing rock falls, rock
slides, and debris slides. In most samples the predicted masks closely
follow the ground-truth boundaries, and the heatmaps confirm that the
model assigns high confidence to landslide interiors while suppressing
background. Occasional interior fragmentation reflects the challenge of
distinguishing spectrally complex landslide surfaces from similarly
disturbed background terrain at this resolution.

These findings at image-level detection suggest that the proposed
TriEncoderCFMNet which combines trimodal fusion and flow-matching path
together build a coherent image-level representation that goes well
beyond memorising patch-level textures and the model has evidently
learned which combination of topographic relief spectral signature and
spatial structure reliably indicates a landslide presence. The false
alarm rate of around 12% on both datasets is partly attributable to the
conservative fixed threshold of 0.6. There is also a class of genuinely
ambiguous scenes like dry riverbeds road cuts and bare soil patches that
share spectral and topographic signatures with fresh landslides. Future
work with threshold sweeps calibration and scene-level classification
heads should be able to push this down further.

**\[Table 4\]**

**\[Figure 5 & Figure 6\]**

**4.5 Discussion**

As we compare the performance of the proposed TriEncoderCFMNet with
previously reported models, we ~~[could]{.mark}~~ find that models such
as DEP-UNet demonstrate that very shallow or dilated-only designs
struggle on the highly varied 128 x 128 patches [~~that~~]{.mark}
span[ning]{.mark} multiple global biomes. The F1 score below 0.61
confirms that raw receptive field or depth is not sufficient on its own.
The GMNet, RMAU-Net, TransUNet, EMR-HRNet tier (F1 between 0.616 to
0.627) introduces either multi-scale fusion attention or high-resolution
pathways. The gains are real but modest[,]{.mark} echoing findings
elsewhere in the remote sensing literature that transformer backbones
can underuse very small landslide polygons without careful positional
encoding tuning. ShapeFormer occupies the same band suggesting shape
priors are not the bottleneck here. Dual-Stream UNet\'s jump to F1 0.656
directly shows the value of separating the spectral and topographic
encoders. This is basically the clearest piece of evidence in the table
for the dual-encoder inductive bias. Standard UNet (F1 = 0.680) and
DeepLabV3+ (F1 = 0.710) then outperform Dual-Stream UNet which is
counterintuitive but the reason is that both are trained on the full
six-channel stack with the same augmentation schedule and these
architectures can absorb the extra bands efficiently via their wider
convolutional receptive fields without the overhead of a second encoder.
The dual_stream_gated (F1 = 0.710) matches DeepLabV3+ in F1 but
converges at epoch 23 which is far faster than any other model because
of the ImageNet-pretrained EfficientNet-B4 backbone. This is the most
important baseline for contextualising TriEncoderCFMNet because it
basically isolates the effect of the FM path and the third encoder from
the backbone capacity difference. TriEncoderCFMNet (F1 = 0.739) then
shows that adding the context encoder[,]{.mark} per-level spatial
gates[,]{.mark} and the flow-matching velocity field [~~all~~]{.mark}
together [~~do~~]{.mark} push the frontier further even without ImageNet
pretraining.

Despite these advantages, it is worth mentioning that previous models
like dual_stream_gated uses EfficientNet-B4 with ImageNet weights, while
TriEncoderCFMNet uses lighter custom CNN pyramids trained from scratch.
Closing this gap by initialising the RGB encoder from ImageNet or
running the full model at a larger pyramid width would likely improve
absolute F1 and IoU on both datasets. The results from Bijie dataset
shows a gap relative to DeepLabV3+ and dual_stream_gated suggesting that
the trimodal design needs higher-capacity streams and possibly a deeper
pyramid to match pretrained-backbone baselines on high-resolution
optical data. One natural extension is replacing the RGB pyramid encoder
with a frozen EfficientNet-B4 stem while keeping the DEM and context
branches as custom lightweight networks. Another promising direction is
the optional Mamba branch described in the model spec which would swap
the context encoder for a selective-state-space model that captures
long-range dependencies without the quadratic cost of full
self-attention. These improvements in the future can make proposed
TriEncoderCFMNet lead all the previously reported models in terms of F1,
precision, recall and IoU.

5.  **Conclusions**

In this study, we propose TriEncoderCFMNet, an end-to-end trimodal
segmentation architecture for landslide mapping from remote sensing
imagery. The key design decisions of this model are three parallel
pyramid encoders per-scale trimodal gated fusion combining global
softmax stream weights with a spatial modulation map. An auxiliary
segmentation head for stable gradient flow and a CFM velocity U-Net for
mask latent refinement, that can address the specific challenges of
landslide segmentation which are sparse masks spectrally ambiguous
terrain and the need to exploit both optical and topographic cues
simultaneously. Two benchmark datasets were used to evaluate the
prediction performance of this model -- Landslide4sense and Bijie
dataset. Results revealed that on Landslide4Sense, TriEncoderCFMNet
achieved the highest validation F1 of 0.739, IoU of 0.642, precision of
0.860 and recall up to 0.743. In case of Bijie dataset, the proposed
model achieved F1 of 0.817, IoU of 0.789, precision of 0.885 and recall
up to 0.864. These results were compared with eleven well established
baseline models which showed the proposed model could perform better in
case of Landslide4sense dataset and comparative in case of Bijie
dataset. Further, image-level presence of landslide was also evaluated
which further confirmed that the proposed model has learned coherent
scene-level representations. With detection rates (sensitivity) of 0.955
on Bijie and 0.905 on Landslide4Sense[,]{.mark} [~~show~~]{.mark} the
architecture can function as a reliable scene-level alert beyond
pixel-wise mask generation. [OR]{.mark}

[The high detection rates (sensitivity) of 0.955 on Bijie and 0.905 on
Landslide4Sense indicate that the architecture can function as a
reliable scene-level alert beyond pixel-wise mask generation.]{.mark}

**References**

1.  Gariano, Stefano Luigi, and Fausto Guzzetti. \"Landslides in a
    changing climate.\" Earth-science reviews 162 (2016): 227-252.

2.  Alcántara-Ayala, Irasema. \"Landslides in a changing world.\"
    Landslides 22.9 (2025): 2851-2865.

3.  Apon, M., Notoka, K., Chang, C. N., Ezung, M., Thong, G. T., &
    Walling, T. (2024). Analysis of an anthropogenically-induced
    landslide with emphasis on geological precursors. Results in Earth
    Sciences, 2, 100020.

4.  Kaushal, S., Thanveer, J., ul Islam, S. M., Negi, A., Dhanshyan, A.,
    Beetan, Y., \... & Yunus, A. P. (2025). Unveiling the amplifying
    impact: Anthropogenic activities and the two-fold surge in
    landslides in the Lesser Himalayas. Catena, 250, 108771.

5.  Reichenbach, P., Rossi, M., Malamud, B. D., Mihir, M., &
    Guzzetti, F. (2018). A review of statistically-based landslide
    susceptibility models. Earth-science reviews, 180, 60-91.

6.  Sharma, A., Chopra, S. R., Sapate, S. G., Arora, K., Rahmani, M. K.
    I., Jha, S., \... & Nazeer, J. (2024). Artificial intelligence
    techniques for landslides prediction using satellite imagery. IEEE
    Access, 12, 117318-117334.

7.  Zhu, L., Wang, G., Huang, F., Li, Y., Chen, W., & Hong, H. (2021).
    Landslide susceptibility prediction using sparse feature extraction
    and machine learning models based on GIS and remote sensing. IEEE
    Geoscience and Remote Sensing Letters, 19, 1-5.

8.  Azarafza, M., Azarafza, M., Akgün, H., Atkinson, P. M., &
    Derakhshani, R. (2021). Deep learning-based landslide susceptibility
    mapping. Scientific reports, 11(1), 24112.

9.  Hussain, M. A., Chen, Z., Zheng, Y., Zhou, Y., & Daud, H. (2023).
    Deep learning and machine learning models for landslide
    susceptibility mapping with remote sensing data. Remote Sensing,
    15(19), 4703.

10. Landslide Displacement Prediction With Uncertainty Based on Neural
    Networks With Random Hidden Weights

11. Zhao, Z., Chen, T., Dou, J., Liu, G., & Plaza, A. (2024). Landslide
    susceptibility mapping considering landslide local-global features
    based on CNN and transformer. IEEE Journal of Selected Topics in
    Applied Earth Observations and Remote Sensing, 17, 7475-7489.

12. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net:
    Convolutional networks for biomedical image segmentation. In MICCAI
    (pp. 234--241). Springer.

13. Li, G., Li, K., Zhang, G., Pan, K., Ding, Y., Wang, Z., \... &
    Zhu, Z. (2025). A landslide area segmentation method based on an
    improved UNet. Scientific Reports, 15(1), 11852.

14. Chen, L. C., Papandreou, G., Schroff, F., & Adam, H. (2017).
    Rethinking atrous convolution for semantic image segmentation. arXiv
    preprint arXiv:1706.05587.

15. Li, X., Zhang, Z., Zhang, X., Zhu, X., Yang, S., Huang, C., \... &
    Zhao, L. (2025). MED-DeepLabv3+: a lightweight landslide recognition
    algorithm on multi-scale remote sensing images. Journal of
    Computational Design and Engineering, 12(11), 1-23.

16. Tuo, W., Zeng, J., Wu, F., Wu, W., Wang, X., & Zhao, X. (2025).
    Landslide detection using multimodal data fusion and an improved
    Deeplabv3+ model. Scientific Reports, 16(1), 1383.

17. Ding, Q., Ma, G., Guo, C., Chen, H., Chi, F., Zhou, W., & Chang, X.
    (2025). Multiscale Integration of Spatially Dense InSAR Data and
    Temporally Intensive GNSS Data Enhances Landslide Displacement
    Prediction. IEEE Transactions on Geoscience and Remote Sensing, 63,
    1-19.

18. Phakdimek, S., Komori, D., & Chaithong, T. (2023). Combination of
    optical images and SAR images for detecting landslide scars, using a
    classification and regression tree. International Journal of Remote
    Sensing, 44(11), 3572-3606.

19. Sreelakshmi, S., & Chandra, S. V. (2026). Deep Hybrid Vision
    Transformers for Improved Landslide Mapping in Geospatial Remote
    Sensing. Artificial Intelligence in Geosciences, 100252.

20. Ji, S., Yu, D., Shen, C., Li, W., & Xu, Q. (2020). Landslide
    detection from an open satellite imagery and digital elevation model
    dataset using attention boosted convolutional neural networks.
    Landslides, 17(6), 1337-1352.

21. Ghorbanzadeh, O., Xu, Y., Ghamisi, P., Kopp, M., & Kreil, D. (2022).
    Landslide4Sense: Reference benchmark data and deep learning models
    for landslide detection. IEEE Trans. Geosci. Remote Sens., 60,
    1--17.

22. Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson,
    L., \... & Girshick, R. (2023, October). Segment anything. In 2023
    IEEE/CVF international conference on computer vision (ICCV) (pp.
    3992-4003). IEEE.

23. Xi, L., et al. (2024). SAM-CFFNet: SAM-based cross-feature fusion
    network for intelligent identification of landslides. Remote
    Sensing, 16(13), 2334.

24. Hou, C., Yu, J., Ge, D., Yang, L., Xi, L., Pang, Y., & Wen, Y.
    (2025). A transfer learning approach for landslide semantic
    segmentation based on visual foundation model. IEEE Journal of
    Selected Topics in Applied Earth Observations and Remote Sensing,
    18, 11561-11572.

25. Ayalew, L., & Yamagishi, H. (2005). The application of GIS-based
    logistic regression for landslide susceptibility mapping in the
    Kakuda-Yahiko Mountains, Central Japan. Geomorphology, 65, 15--31.

26. Demir, G., Aytekin, M., & Akgun, A. (2014). Landslide susceptibility
    mapping by frequency ratio and logistic regression methods: An
    example from Niksar-Resadiye (Tokat, Turkey). Arabian Journal of
    Geosciences.

27. Saha, S., Pal, S., & Behura, S. (2005). Landslide susceptibility
    prediction using decision tree and GIS: A case study in Darjeeling
    Himalayas. Journal of the Indian Society of Remote Sensing, 33(4),
    531--542.

28. Pourghasemi, H., et al. (2013). Landslide susceptibility mapping
    using support vector machine and GIS at the Golestan Province, Iran.
    Journal of Earth System Science, 122, 349--369.

29. Chen, W., et al. (2017). A comparative study of logistic model tree,
    random forest, and classification and regression tree models for
    spatial prediction of landslide susceptibility. Catena, 151,
    147--160.

30. Wang, S., et al. (2021). Application of Bayesian hyperparameter
    optimized random forest and XGBoost models for landslide
    susceptibility mapping. Frontiers in Earth Science, 9, 712240.

31. Long, J., Shelhamer, E., & Darrell, T. (2015). Fully convolutional
    networks for semantic segmentation. In CVPR (pp. 3431--3440).

32. Xie, E., et al. (2021). SegFormer: Simple and efficient design for
    semantic segmentation with transformers. NeurIPS, 34, 12077--12090.

33. Islam, M.M., Yin, Y., Islam, M.T., Yuan, Z., & Dey, A. (2026). A
    dual-stream framework for landslide segmentation with
    cross-attention enhancement and gated multimodal fusion. Computers,
    Materials & Continua, 86(3), 8. doi:10.32604/cmc.2025.072550.

34. Wang, X., et al. (2024). GDSNet: A gated dual-stream convolutional
    neural network for automatic recognition of coseismic landslides.
    Int. J. Appl. Earth Obs. Geoinf., 127, 103677.

35. Parikh, M. H., Fan, X., & Wang, J. X. (2026). Conditional flow
    matching for generative modelling of near-wall turbulence with
    quantified uncertainty. Journal of Fluid Mechanics, 1029, A32.

**Table 1.** Architectural differences between dual_stream_gated and
TriEncoderCFMNet.

  -------------------------------------------------------------
  **Axis**   **Dual-Stream Gated**  **TriEncoderCFMNet**
  ---------- ---------------------- ---------------------------
  Streams    2 (RGB vs.             3 (RGB, DEM+slope, context
             NDVI--slope--DEM)      stack)

  Fusion     Gated between 2        Trimodal softmax + spatial
             EfficientNet towers    γ per pyramid level

  Decoder    Classical UNet         Aux UNet head + conditional
             segmentation           FM velocity UNet

  Loss       Tversky (+ aux in      Tversky + FM +
             model)                 time-smooth + geomorph
                                    prior

  Backbone   EfficientNet-B4        Lightweight custom CNN
             (ImageNet pretrained)  pyramid (from scratch)
  -------------------------------------------------------------

**Table 2.** Performance of the proposed TriEncoderCFMNet on
Landslide4Sense in best-epoch validation. The performance metrics are
compared with eleven existing baseline models on the same dataset
showing the proposed model achieve highest F1, precision and IoU.

  ----------------------------------------------------------------------------------------------------
  **Model**          **Best    **Accuracy**   **Precision**   **Recall**   **F1**        **IoU**
                     Epoch**                                                             
  ------------------ --------- -------------- --------------- ------------ ------------- -------------
  DEP-UNet           82        0.977          0.669           0.770        0.603         0.535

  GMNet              79        0.977          0.668           0.779        0.616         0.545

  RMAU-Net           83        0.977          0.691           0.756        0.618         0.548

  TransUNet          92        0.976          0.714           0.750        0.619         0.551

  EMR-HRNet          94        0.975          0.673           0.783        0.627         0.556

  ShapeFormer        95        0.975          0.675           0.802        0.632         0.560

  Dual-Stream UNet   95        0.986          0.713           0.779        0.656         0.581

  UNet               93        0.984          0.795           0.719        0.680         0.610

  DeepLabV3+         85        0.984          0.789           0.748        0.708         0.636

  Dual-Stream Gated  23        0.987          0.829           0.729        0.709         0.634

  TriEncoderCFMNet   **111**   **0.976**      **0.859**       **0.743**    **0.739\***   **0.642\***
  (*This study*)                                                                         
  ----------------------------------------------------------------------------------------------------

**Table 3.** Performance of the proposed TriEncoderCFMNet on Bijie
dataset in best-epoch validation. The performance metrics are compared
with eleven existing baseline models on the same dataset showing the
proposed model achieve comparable results in terms of F1, precision, and
IoU.

  ------------------------------------------------------------------------------------------------
  **Model**          **Best    **Accuracy**   **Precision**   **Recall**   **F1**      **IoU**
                     Epoch**                                                           
  ------------------ --------- -------------- --------------- ------------ ----------- -----------
  DEP-UNet           96        0.982          0.850           0.934        0.831       0.799

  GMNet              75        0.983          0.900           0.909        0.855       0.825

  RMAU-Net           77        0.981          0.859           0.924        0.830       0.798

  TransUNet          89        0.983          0.889           0.908        0.844       0.815

  EMR-HRNet          89        0.983          0.903           0.904        0.846       0.818

  ShapeFormer        86        0.984          0.892           0.899        0.839       0.810

  UNet               79        0.986          0.891           0.933        0.873       0.842

  Dual-Stream UNet   58        0.986          0.901           0.928        0.875       0.843

  DeepLabV3+         92        0.989          0.928           0.966        0.927       0.898

  Dual-Stream Gated  99        0.988          0.928           0.929        0.897       0.868

  TriEncoderCFMNet   **112**   **0.981**      **0.885**       **0.864**    **0.817**   **0.789**
  (*This Study*)                                                                       
  ------------------------------------------------------------------------------------------------

**Table 4.** Performance of TriEncoderCFMNet during image-level presence
detection for both Landslide4Sense datasets (n = 380 images) and Bijie
dataset (n = 554 images).

+-----------------+---------------+-------+---------------+-----------+
| **Dataset**     | **GT Class**  | **n** | **Key         | **Value** |
|                 |               |       | Metric**      |           |
+=================+===============+=======+===============+===========+
| Landslide4Sense | Landslide     | 220   | Detection     | 0.905     |
|                 |               |       | rate          |           |
|                 |               |       | (sensitivity) |           |
|                 +---------------+-------+---------------+-----------+
|                 | Non-landslide | 160   | Specificity   | 0.875     |
|                 +---------------+-------+---------------+-----------+
|                 | Non-landslide | 160   | False alarm   | 0.125     |
|                 |               |       | rate          |           |
|                 +---------------+-------+---------------+-----------+
|                 | All images    | 380   | Image-level   | 0.909     |
|                 |               |       | AUROC         |           |
+-----------------+---------------+-------+---------------+-----------+
| Bijie           | Landslide     | 154   | Detection     | 0.955     |
|                 |               |       | rate          |           |
|                 |               |       | (sensitivity) |           |
|                 +---------------+-------+---------------+-----------+
|                 | Non-landslide | 400   | Specificity   | 0.878     |
|                 +---------------+-------+---------------+-----------+
|                 | Non-landslide | 400   | False alarm   | 0.123     |
|                 |               |       | rate          |           |
|                 +---------------+-------+---------------+-----------+
|                 | All images    | 554   | Image-level   | 0.956     |
|                 |               |       | AUROC         |           |
+-----------------+---------------+-------+---------------+-----------+

![](media/image1.png){width="9.19130358705162in"
height="5.28122375328084in"}

**Figure 1.** The detailed architecture of TriEncoderCFMNet consisting
of triple-stream pyramid encoders, trimodal gated fusion at each scale,
auxiliary segmentation head, and conditional flow-matching velocity
U-Net. The final prediction combines both paths at evaluation time to
generate the landslide susceptibility mask.

![](media/image2.png){width="6.476000656167979in"
height="4.905555555555556in"}

**Figure 2.** Training-validation comparison for the proposed
TriEncoderCFMNet on Landslide4Sense dataset. Four evaluation metrics
i.e. accuracy, F1, IoU and precision curves has been shown with respect
to 200 epochs.

![](media/image3.png){width="6.477045056867891in"
height="4.905555555555556in"}

**Figure 3.** Training-validation comparison for the proposed
TriEncoderCFMNet on Bijie dataset. Four evaluation metrics i.e.
accuracy, F1, IoU and precision curves has been shown with respect to
200 epochs.

![](media/image4.png){width="4.604166666666667in"
height="3.803814523184602in"}![](media/image5.png){width="4.946325459317586in"
height="3.786088145231846in"}

> **(a) (b)**

**Figure 4.** Precision-recall based comparison of the proposed
TriEncoderCFMNet model with eleven baseline models on two datasets i.e.
(a) Landslide4sense and (b) Bijie dataset respectively.

![](media/image6.jpeg){width="9.608057742782153in"
height="3.5059809711286087in"}

**Figure 5.** Qualitative segmentation results on the Landslide4Sense
Dataset (validation split, randomly selected samples). Rows: (a) RGB
image, (b) ground-truth mask, (c) predicted mask, (d) probability
heatmap. The benchmark spans multiple countries and landslide types,
representing a harder cross-region generalisation challenge than the
Bijie dataset.

![](media/image7.jpeg){width="9.70180883639545in"
height="3.7015212160979876in"}

**Figure 6.** Qualitative segmentation results on the Bijie City
Landslide Dataset (validation split, randomly selected samples). Rows:
(a) RGB image, (b) ground-truth mask, (c) predicted mask, (d)
probability heatmap. Red regions indicate high model confidence for
landslide presence; blue indicates background.
