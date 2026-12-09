import re

with open('final_manuscript.tex', 'r') as f:
    text = f.read()

text = text.replace("to 200 epochs\n\\end{figure*}", "to 200 epochs.}\n\\end{figure*}")
text = text.replace("challenge than the Bijie dataset\n\\end{figure*}", "challenge than the Bijie dataset.}\n\\end{figure*}")
text = text.replace("blue indicates background\n\\end{figure*}", "blue indicates background.}\n\\end{figure*}")

with open('final_manuscript.tex', 'w') as f:
    f.write(text)
