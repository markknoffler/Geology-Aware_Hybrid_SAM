import docx

doc = docx.Document('Samreedh_Hridoy_Revised_Sangeeta_Manuscript_v1.docx')
print(f"Number of tables in docx: {len(doc.tables)}")
for i, table in enumerate(doc.tables):
    print(f"Table {i+1} has {len(table.rows)} rows")
