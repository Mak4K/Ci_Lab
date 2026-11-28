from pypdf import PdfWriter

writer = PdfWriter()
writer.append("CI_240121_E2_P2 (1).docx.pdf")
writer.append("2.pdf")

with open("merged.pdf", "wb") as f:
    writer.write(f)