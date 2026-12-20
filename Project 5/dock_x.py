from pypdf import PdfWriter

writer = PdfWriter()
writer.append("CI_240121_E2_P5.pdf")
writer.append("Project5_Code_Appendix.pdf")

with open("merged.pdf", "wb") as f:
    writer.write(f)