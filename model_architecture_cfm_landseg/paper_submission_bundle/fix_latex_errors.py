import re

with open('final_manuscript.tex', 'r') as f:
    text = f.read()

# Fix \end{table*}\end{table*}
text = text.replace(r'\end{table*}\end{table*}', r'\end{table*}')

# Fix Unicode gamma
text = text.replace('γ', r'$\gamma$')

with open('final_manuscript.tex', 'w') as f:
    f.write(text)

