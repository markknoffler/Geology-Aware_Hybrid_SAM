import re

with open('final_manuscript.tex', 'r') as f:
    text = f.read()

text = re.sub(r'\\begin\{table\*\}.*?\\end\{table\*\}', '', text, flags=re.DOTALL)

with open('new_tables.tex', 'r') as f:
    tables_str = f.read()

tables = tables_str.strip().split('\\end{table*}\n')
tables = [t + '\\end{table*}' for t in tables if t.strip()]

t1 = '\n\n' + tables[0] + '\n\n'
t2 = '\n\n' + tables[1] + '\n\n'
t3 = '\n\n' + tables[2] + '\n\n'
t4 = '\n\n' + tables[3] + '\n\n'

fig1 = r"""
\begin{figure*}[htbp]
\centering
\includegraphics[width=\linewidth]{media/image1.png}
\caption{The detailed architecture of TriEncoderCFMNet consisting of triple-stream pyramid encoders, trimodal gated fusion at each scale, auxiliary segmentation head, and conditional flow-matching velocity U-Net. The final prediction combines both paths at evaluation time to generate the landslide susceptibility mask.}
\end{figure*}
"""

text = text.replace('reach the prediction.', 'reach the prediction.\n' + fig1)
text = text.replace('summarised in Table 1 below.', 'summarised in Table 1 below.' + t1)
text = text.replace('beyond pixel-wise mask generation.', 'beyond pixel-wise mask generation.' + t4)

# For Table 2 and Table 3, find the exact strings
m2 = re.search(r'Table 2 and Figure 2 summarises.*?TriEncoderCFMNet on Landslide4Sense\.', text, flags=re.DOTALL)
if m2:
    text = text.replace(m2.group(0), m2.group(0) + t2)

m3 = re.search(r'Table 3 and Figure 3 summarises.*?TriEncoderCFMNet on Bijie\.', text, flags=re.DOTALL)
if m3:
    text = text.replace(m3.group(0), m3.group(0) + t3)

with open('final_manuscript.tex', 'w') as f:
    f.write(text)

