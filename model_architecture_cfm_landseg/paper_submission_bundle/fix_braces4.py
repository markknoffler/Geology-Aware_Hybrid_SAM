with open('final_manuscript.tex', 'r') as f:
    text = f.read()

text = text.replace(r"\def\labelenumi{\arabic{enumi}", r"\def\labelenumi{\arabic{enumi}.}")
text = text.replace(r"\def\labelenumii{\arabic{enumii}", r"\def\labelenumii{\arabic{enumii}.}")

with open('final_manuscript.tex', 'w') as f:
    f.write(text)
