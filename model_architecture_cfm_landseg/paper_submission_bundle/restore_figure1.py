import re

with open('final_manuscript.tex', 'r') as f:
    text = f.read()

restored_text = r"""auxiliary segmentation head. Figure 1 shows the complete data flow of
the architecture where the three input streams enter three independent
Pyramid Encoders, producing multi-scale feature pyramids at three
resolution levels. These pyramids feed the Trimodal Gated Fusion module,
producing a fused pyramid that in turn, branches into two paths. One is
the auxiliary segmentation head for direct pixel prediction, and the
other is the CFM velocity U-Net that refines a latent noise sample
towards the mask. For evaluation, the final logits combine both paths to
reach the prediction.

\begin{figure*}[htbp]
\centering
\includegraphics[width=\linewidth]{media/image1.png}
\caption{The detailed architecture of TriEncoderCFMNet consisting of triple-stream pyramid encoders, trimodal gated fusion at each scale, auxiliary segmentation head, and conditional flow-matching velocity U-Net. The final prediction combines both paths at evaluation time to generate the landslide susceptibility mask.}
\end{figure*}
"""

text = text.replace('auxiliary segmentation head.\n\subsection{Problem notation}', restored_text + '\n\\subsection{Problem notation}')

with open('final_manuscript.tex', 'w') as f:
    f.write(text)

