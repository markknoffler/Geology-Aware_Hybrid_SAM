import re

with open('pristine_manuscript.tex', 'r') as f:
    pristine = f.read()

with open('final_manuscript.tex', 'r') as f:
    final = f.read()

# We need to extract the tabular data from pristine and put it into final_manuscript
def extract_longtable(pristine, start_marker):
    start_idx = pristine.find(start_marker)
    if start_idx == -1: return None
    lt_start = pristine.rfind('\\begin{longtable}', 0, start_idx)
    lt_end = pristine.find('\\end{longtable}', lt_start) + len('\\end{longtable}')
    # return the table data but change longtable to tabular and remove \endhead etc.
    table_content = pristine[lt_start:lt_end]
    table_content = table_content.replace('\\begin{longtable}', '\\begin{tabular}')
    table_content = table_content.replace('\\end{longtable}', '\\end{tabular}')
    table_content = re.sub(r'\\endhead\n', '', table_content)
    table_content = re.sub(r'\\bottomrule\\noalign\{\}\n', '', table_content)
    table_content = re.sub(r'\\endlastfoot\n', '', table_content)
    table_content = table_content.replace('\\toprule\\noalign{}', '\\toprule\n')
    table_content = table_content.replace('\\midrule\\noalign{}', '\\midrule\n')
    return table_content

# Extract Table 2 data (Landslide4Sense)
table2_data = extract_longtable(pristine, 'Dual-Stream Gated & 99 & 0.988 & 0.928')

# Extract Table 3 data (Bijie)
table3_data = extract_longtable(pristine, 'Dual-Stream Gated & 88 & 0.970 & 0.887')

# Extract Table 4 data (Image-level)
table4_data = extract_longtable(pristine, 'Image-level AUROC & 0.909')

print("Table 2 data extracted:", table2_data is not None)
print("Table 3 data extracted:", table3_data is not None)
print("Table 4 data extracted:", table4_data is not None)

