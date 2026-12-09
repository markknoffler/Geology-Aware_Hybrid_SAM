import re

with open('final_manuscript.tex', 'r') as f:
    text = f.read()

title_block = r"""\twocolumn[{%
\begin{center}
\rule{\linewidth}{2pt}\vspace{0.3cm}
{\huge \textbf{Cross-Region Landslide Segmentation with TriEncoderCFMNet: Trimodal Gated Fusion and Conditional Flow Matching}\par}
\vspace{0.3cm}\rule{\linewidth}{1pt}\vspace{0.5cm}
{\large \textbf{Samreedh Bhuyan, Debasish Saikia, and Hridoy Jyoti Mahanta}\par}
{\large \textit{School of Computing Sciences, KIIT University / CSIR-North East Institute of Science and Technology}\par}
\vspace{0.5cm}
\end{center}
\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{main_example_crop.png}
\end{figure}
}]
"""

# The existing block starts after \begin{document}
# Let's find \begin{document}
doc_idx = text.find(r'\begin{document}')
abstract_idx = text.find(r'\textbf{Abstract}')

new_text = text[:doc_idx + len(r'\begin{document}') + 1] + "\n" + title_block + "\n\n" + text[abstract_idx:]

with open('final_manuscript.tex', 'w') as f:
    f.write(new_text)

