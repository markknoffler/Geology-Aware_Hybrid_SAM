import re

with open('final_manuscript.tex', 'r') as f:
    text = f.read()

# Enable section numbering in LaTeX
text = text.replace(r"\setcounter{secnumdepth}{-\maxdimen} % remove section numbering", r"% \setcounter{secnumdepth}{-\maxdimen}")

# We will just manually replace the specific section headers, and remove the \begin{enumerate} and \end{enumerate} blocks around them.
# It is safer to do this with targeted regexes or explicit replacements for the known headings.

# Remove all \begin{enumerate}, \end{enumerate}, \def\labelenumi..., \setcounter{enumi}... that are used for sections.
# But wait, there might be REAL lists in the text! We only want to remove the ones for headings.
# Actually, the user's main requests are:
# "Discussion is section 5"
# "Conclusion is section 6"
# "Under section 4, renumber as 4.1, 4.2... Not 1, 2, 3.."

# Let's just find the text block for section 4, 5, 6 and fix them.
pass
