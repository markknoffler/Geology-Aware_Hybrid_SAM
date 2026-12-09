with open('final_manuscript.tex', 'r') as f:
    text = f.read()

text = text.replace(
    "has been shown with respect to\n200 epochs\n\\end{figure*}",
    "has been shown with respect to\n200 epochs.}\n\\end{figure*}"
)
text = text.replace(
    "has been shown with respect to\n200 epochs\n",
    "has been shown with respect to\n200 epochs.}\n"
)
# Check others
text = text.replace("challenge than the Bijie dataset\n", "challenge than the Bijie dataset.}\n")
text = text.replace("blue indicates background\n", "blue indicates background.}\n")

with open('final_manuscript.tex', 'w') as f:
    f.write(text)
