import re

with open('final_manuscript.tex', 'r') as f:
    text = f.read()

text = text.replace(r"\setcounter{secnumdepth}{-\maxdimen}", r"% \setcounter{secnumdepth}{-\maxdimen}")

# Fix "Table X: Table X." and "Figure X: Figure X." by removing \textbf{Table X.} from \caption{...}
# e.g., \caption{\textbf{Table 1.} Architectural differences...} -> \caption{Architectural differences...}
text = re.sub(r"\\caption\{\\textbf\{(Table|Figure)\s+\d+\.\}\s*", r"\\caption{", text)

# Add caption to Table 5
table5_caption = r"""\begin{table*}[htbp]
\centering
\caption{Scene-level evaluation metrics on Landslide4Sense and Bijie datasets.}
\begin{tabular}[]{@{}"""
text = text.replace(r"""\begin{table*}[htbp]
\centering
\begin{tabular}[]{@{}""", table5_caption)


# Now fix the enumerate-based sections!
sections = [
    ("Introduction", 1),
    ("Related works", 1),
    ("Proposed method", 1),
    ("TriEncoderCFMNet architecture", 2),
    ("Problem notation", 2),
    ("Triple-stream pyramid encoders", 2),
    ("Trimodal gated fusion", 2),
    ("Auxiliary segmentation head", 2),
    ("Conditional flow matching (CFM)", 2),
    ("Loss functions", 2),
    (r"Geomorphological alignment loss (\emph{L\textsubscript{geo}})", 2),
    ("Training protocol", 2),
    ("Experiments", 1),
    ("Datasets", 2),
    ("Predictions on Landslide4Sense dataset", 2),
    ("Prediction on Bijie dataset", 2),
    ("Image-level landslide detection", 2)
]

for title, level in sections:
    # Handle \item \textbf{Title}
    search_str = "\\item\n  \\textbf{" + title + "}"
    if level == 1:
        replace_str = "\\section{" + title + "}"
    else:
        replace_str = "\\subsection{" + title + "}"
    text = text.replace(search_str, replace_str)
    
    # Also in case it's on the same line
    search_str2 = "\\item \\textbf{" + title + "}"
    text = text.replace(search_str2, replace_str)
    
    # Also in case without \item (some don't have it)
    search_str3 = "\\textbf{" + title + "}"
    # only replace if not already replaced by section/subsection
    # text = text.replace(search_str3, replace_str) # risky, might replace normal text

# Also fix the Discussion and Conclusion which don't have \item or have wrong numbers
text = text.replace(r"\textbf{4.5 Discussion}", r"\section{Discussion}")
text = text.replace(r"\textbf{Conclusions}", r"\section{Conclusion}")

# Clean up the \begin{enumerate}, \end{enumerate}, \def\labelenumi..., \setcounter... before references
parts = text.split(r"\textbf{References}")
if len(parts) == 2:
    main_text = parts[0]
    bib_text = parts[1]
    
    main_text = main_text.replace(r"\begin{enumerate}", "")
    main_text = main_text.replace(r"\end{enumerate}", "")
    main_text = re.sub(r"\\def\\labelenumi\{.*?\}\n?", "", main_text)
    main_text = re.sub(r"\\def\\labelenumii\{.*?\}\n?", "", main_text)
    main_text = re.sub(r"\\setcounter\{enumi\}\{.*?\}\n?", "", main_text)
    
    text = main_text + r"\section*{References}" + bib_text

# Remove the figure 1 citation text
text = text.replace(r"To provide an immediate perspective on the capabilities of the proposed architecture, Figure 1 displays representative qualitative segmentation results derived from randomly selected validation samples. These visualisations illustrate how the prediction probability heatmaps and final segmentation masks precisely align with ground-truth labels across varied topographies.", "")

# Remove the first figure block
fig_block = r"""\begin{center}
\includegraphics[width=\linewidth,height=0.4\textheight,keepaspectratio]{main_example_crop.png}
\end{center}
\vspace{0.5cm}"""
text = text.replace(fig_block, "")

with open('final_manuscript.tex', 'w') as f:
    f.write(text)
