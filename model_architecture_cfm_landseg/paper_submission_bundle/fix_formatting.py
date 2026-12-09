import re

with open('final_manuscript.tex', 'r') as f:
    text = f.read()

# Fix the first page empty issue by making the title block image smaller so it fits well.
# \includegraphics[width=0.9\linewidth]{main_example_crop.png} -> \includegraphics[width=\linewidth,height=0.4\textheight,keepaspectratio]{main_example_crop.png}
text = text.replace(r"\includegraphics[width=0.9\linewidth]{main_example_crop.png}", r"\includegraphics[width=\linewidth,height=0.4\textheight,keepaspectratio]{main_example_crop.png}")

# Fix the algorithm float spacing by adding float tweaks to preamble, and changing algorithm to [ht!]
text = text.replace(r"\begin{algorithm}[htbp]", r"\begin{algorithm}[ht!]")

# Also add float tweaking to preamble to prevent sparse float pages
float_tweaks = r"""
\renewcommand{\topfraction}{0.95}
\renewcommand{\bottomfraction}{0.95}
\renewcommand{\textfraction}{0.05}
\renewcommand{\floatpagefraction}{0.9}
"""
text = text.replace(r"\begin{document}", float_tweaks + "\n" + r"\begin{document}")

with open('final_manuscript.tex', 'w') as f:
    f.write(text)
