import docx
from docx.document import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.text.paragraph import Paragraph

def iter_block_items(parent):
    if isinstance(parent, Document):
        parent_elm = parent.element.body
    else:
        raise ValueError("something's not right")
    
    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            # Not yielding tables for this simple script
            pass

doc = docx.Document('Samreedh_Hridoy_Revised_Sangeeta_Manuscript_v1.docx')
with open('docx_structure.txt', 'w', encoding='utf-8') as f:
    for block in iter_block_items(doc):
        text = block.text.strip()
        if text:
            f.write(f"TEXT: {text[:100]}...\n")
        
        # Check for images in the paragraph xml
        xml = block._element.xml
        if 'pic:pic' in xml or 'a:blip' in xml or 'Graphic' in xml:
            f.write(f">>> CONTAINS IMAGE <<<\n")

