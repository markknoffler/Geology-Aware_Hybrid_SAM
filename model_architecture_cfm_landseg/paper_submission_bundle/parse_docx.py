import docx

doc = docx.Document('Samreedh_Hridoy_Revised_Sangeeta_Manuscript_v1.docx')
with open('docx_content.txt', 'w', encoding='utf-8') as f:
    for para in doc.paragraphs:
        f.write(para.text + '\n')
