import re

with open('final_manuscript.tex', 'r') as f:
    text = f.read()

# Fix the orphaned ".}" leftovers from my bad regex
text = re.sub(r"^\s*\.\}\s*\n", "", text, flags=re.MULTILINE)
text = re.sub(r"^\s*\.\}\s*", "", text, flags=re.MULTILINE)
text = re.sub(r"\.\}", "", text) # just catch any rogue ones

# Fix any stray \item before sections
text = re.sub(r"^\s*\\item\s*\n\s*\\section", r"\\section", text, flags=re.MULTILINE)
text = re.sub(r"^\s*\\item\s*\n\s*\\subsection", r"\\subsection", text, flags=re.MULTILINE)

# Also wait, some \item \textbf{...} weren't replaced because of spacing!
sections = [
    ("Datasets", 2),
    ("Predictions on Landslide4Sense dataset", 2),
    ("Prediction on Bijie dataset", 2),
    ("Image-level landslide detection", 2)
]

for title, level in sections:
    # Use re.sub to handle any amount of whitespace
    if level == 1:
        replace_str = r"\\section{" + title + r"}"
    else:
        replace_str = r"\\subsection{" + title + r"}"
    
    pattern = r"\\item\s*\\textbf\{" + re.escape(title) + r"\}"
    text = re.sub(pattern, replace_str, text, flags=re.MULTILINE)
    
    # Also handle if they are on separate lines
    pattern2 = r"\\item\s*\n\s*\\textbf\{" + re.escape(title) + r"\}"
    text = re.sub(pattern2, replace_str, text, flags=re.MULTILINE)

# Also we need to check if there are ANY OTHER \item left outside an enumerate block?
# The document might still have a random \item. Let's just write and check.

with open('final_manuscript.tex', 'w') as f:
    f.write(text)
