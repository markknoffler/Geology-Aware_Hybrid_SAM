import re

with open('pristine_manuscript.tex', 'r') as f:
    pristine = f.read()

with open('final_manuscript.tex', 'r') as f:
    final = f.read()

# 1. Extract the 5 longtable blocks from pristine
longtables = []
start_idx = 0
for _ in range(5):
    idx = pristine.find(r'\begin{longtable}', start_idx)
    if idx == -1: break
    end_idx = pristine.find(r'\end{longtable}', idx) + len(r'\end{longtable}')
    longtables.append(pristine[idx:end_idx])
    start_idx = end_idx

# longtables[0] = Algorithm 1 (skip)
# longtables[1] = Table 1
# longtables[2] = Table 2
# longtables[3] = Table 3
# longtables[4] = Table 4

def convert_lt_to_tabular(lt_str):
    s = lt_str.replace(r'\begin{longtable}', r'\begin{tabular}')
    s = s.replace(r'\end{longtable}', r'\end{tabular}')
    s = re.sub(r'\\endhead\s*', '', s)
    s = re.sub(r'\\bottomrule\s*\\noalign\{\}\s*', '', s)
    s = re.sub(r'\\endlastfoot\s*', '', s)
    s = s.replace(r'\toprule\noalign{}', r'\toprule')
    s = s.replace(r'\midrule\noalign{}', r'\midrule')
    return s

table1_tab = convert_lt_to_tabular(longtables[1])
table2_tab = convert_lt_to_tabular(longtables[2])
table3_tab = convert_lt_to_tabular(longtables[3])
table4_tab = convert_lt_to_tabular(longtables[4])

# We will just write these to a file so we can view them and insert them using sed or python.
with open('tables_extracted.tex', 'w') as f:
    f.write("=== TABLE 1 ===\n")
    f.write(table1_tab + "\n")
    f.write("=== TABLE 2 ===\n")
    f.write(table2_tab + "\n")
    f.write("=== TABLE 3 ===\n")
    f.write(table3_tab + "\n")
    f.write("=== TABLE 4 ===\n")
    f.write(table4_tab + "\n")
