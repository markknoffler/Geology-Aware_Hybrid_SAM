import re

with open('pristine_manuscript.tex', 'r') as f:
    pristine = f.read()

longtables = []
start_idx = 0
for _ in range(5):
    idx = pristine.find(r'\begin{longtable}', start_idx)
    if idx == -1: break
    end_idx = pristine.find(r'\end{longtable}', idx) + len(r'\end{longtable}')
    longtables.append(pristine[idx:end_idx])
    start_idx = end_idx

def convert_lt_to_tabular(lt_str):
    s = lt_str.replace(r'\begin{longtable}', r'\begin{tabular}')
    s = s.replace(r'\end{longtable}', r'\end{tabular}')
    s = re.sub(r'\\endhead\s*', '', s)
    s = re.sub(r'\\bottomrule\s*\\noalign\{\}\s*', '', s)
    s = re.sub(r'\\endlastfoot\s*', '', s)
    s = s.replace(r'\toprule\noalign{}', r'\toprule')
    s = s.replace(r'\midrule\noalign{}', r'\midrule')
    s = s.replace(r'\bottomrule', r'\bottomrule')
    return s

table1_data = convert_lt_to_tabular(longtables[1])
table2_data = convert_lt_to_tabular(longtables[2])
table3_data = convert_lt_to_tabular(longtables[3])
table4_data = convert_lt_to_tabular(longtables[4])

with open('new_tables.tex', 'w') as f:
    f.write(r"""
\begin{table*}[htbp]
\centering
\caption{Architectural differences between dual\_stream\_gated and TriEncoderCFMNet.}
""" + table1_data + r"""
\end{table*}
""")

    f.write(r"""
\begin{table*}[htbp]
\centering
\caption{Performance of the proposed TriEncoderCFMNet on Landslide4Sense in best-epoch validation. The performance metrics are compared with eleven existing baseline models on the same dataset showing the proposed model achieve highest F1, precision and IoU.}
""" + table2_data + r"""
\end{table*}
""")

    f.write(r"""
\begin{table*}[htbp]
\centering
\caption{Performance of the proposed TriEncoderCFMNet on Bijie dataset in best-epoch validation. The performance metrics are compared with eleven existing baseline models on the same dataset showing the proposed model achieve comparable results in terms of F1, precision, and IoU.}
""" + table3_data + r"""
\end{table*}
""")

    f.write(r"""
\begin{table*}[htbp]
\centering
\caption{Performance of TriEncoderCFMNet during image-level presence detection for both Landslide4Sense datasets (n = 380 images) and Bijie dataset (n = 554 images).}
""" + table4_data + r"""
\end{table*}
""")
