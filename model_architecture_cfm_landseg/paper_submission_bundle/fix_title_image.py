with open('final_manuscript.tex', 'r') as f:
    text = f.read()

# Replace \begin{figure}[H] \centering \includegraphics... \end{figure} 
# with \begin{center} \includegraphics... \end{center}
text = text.replace(r"""\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{main_example_crop.png}
\end{figure}""", r"""\vspace{0.5cm}
\begin{center}
\includegraphics[width=0.9\linewidth]{main_example_crop.png}
\end{center}
\vspace{0.5cm}
""")

with open('final_manuscript.tex', 'w') as f:
    f.write(text)
