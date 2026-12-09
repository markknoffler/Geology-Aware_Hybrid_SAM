import re

with open('final_manuscript.tex', 'r') as f:
    text = f.read()

def balance_caption(text):
    out_lines = []
    lines = text.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i]
        if '\\caption{' in line:
            # check if this caption has a closing brace.
            # this is a bit tricky, let's just collect the string until the next LaTeX command or empty line
            # Wait, if we removed the '}' at the end of the sentence, it's probably missing from the end of the paragraph.
            # Let's count braces for the whole caption block until we hit \begin, \end, or empty line.
            
            # Since the user specifically had missing braces at the end of sentences that ended with .
            pass
        out_lines.append(line)
        i += 1
    return '\n'.join(out_lines)

# Instead of complex logic, I'll just restore the original file from the docx!
# Wait, I don't want to re-run the whole docx to latex.
# Let's just find the missing braces.
# I will print out all captions and the next 5 lines to see where the brace is missing.

# Actually, I know which ones are missing: ALL of them that I regex'd!
# My regex was: re.sub(r"\\caption\{\\textbf\{(Table|Figure)\s+\d+\.\}\s*", r"\\caption{", text)
# Wait, NO, my regex did NOT delete the closing brace!
# The ONLY reason the closing brace was deleted was because I ran:
# text = re.sub(r"\.\}", "", text)
# So ANY text that ended with ".}", lost its "} "!
# This means:
# "Landslide4Sense dataset." -> "Landslide4Sense dataset"
# "Bijie dataset." -> "Bijie dataset"
# Let's just grep for "\caption" and manually add the braces.

