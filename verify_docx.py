from docx import Document
import os

doc = Document("Chapter 4 and 5.docx")
print(f"Paragraphs: {len(doc.paragraphs)}")
print(f"Tables: {len(doc.tables)}")
print(f"Images: {len(doc.inline_shapes)}")
size_kb = round(os.path.getsize("Chapter 4 and 5.docx") / 1024, 1)
print(f"File size: {size_kb} KB")
