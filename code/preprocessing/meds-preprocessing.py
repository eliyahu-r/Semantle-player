import pdfplumber
import re
import os


def extract_clean_text_from_pdf(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    lines = text.strip().split('\n')

    removal_patterns = [
        r'\b(DOI|ISSN|©|Springer|Elsevier|All rights reserved|Published by)\b',
        r'^\s*(Received|Accepted|Published online|Abstract|Supplementary material)',
        r'^\s*[*\-=_]{3,}\s*$',
        r'^\s*(Table|Figure|Fig)\s+[\d\.]',
    ]
    header_patterns = [
        r'^CMLS.*$', r'^\s*\d{4}.*$', r'^.*Birkhäuser.*$', r'^.*Verlag.*$', r'^.*Journal of.*$'
    ]
    author_affiliation_patterns = [
        r'.*University.*',
        r'.*,\s*(France|USA|Germany|Israel|UK|Italy|Spain).*',
        r'.*Faculty of.*',
        r'.*Department of.*',
        r'.*\([A-Z][a-z]+\)$'
    ]

    clean_lines = []
    paragraph_buffer = []
    ref_start_index = None

    for idx, line in enumerate(lines):
        stripped = line.strip()

        if re.match(r'^\s*\d+\s+[A-Z][a-z]+\b', stripped):
            ref_start_index = idx
            break

        if (
            any(re.search(pat, stripped) for pat in removal_patterns) or
            any(re.search(pat, stripped) for pat in header_patterns) or
            any(re.search(pat, stripped) for pat in author_affiliation_patterns)
        ):
            continue

        if len(stripped) < 5:
            if paragraph_buffer:
                clean_lines.append(' '.join(paragraph_buffer))
                clean_lines.append('')
                paragraph_buffer = []
            continue

        paragraph_buffer.append(stripped)

    if paragraph_buffer:
        clean_lines.append(' '.join(paragraph_buffer))

    if ref_start_index is not None:
        clean_lines = clean_lines[:ref_start_index]

    return '\n\n'.join(clean_lines).strip()


def convert_all_pdfs_in_folder(input_folder, output_folder):
    pdf_files = sorted([f for f in os.listdir(input_folder) if f.lower().endswith(".pdf")])

    for i, filename in enumerate(pdf_files, start=1):
        pdf_path = os.path.join(input_folder, filename)
        print(f"Processing file no.{i}")

        clean_text = extract_clean_text_from_pdf(pdf_path)
        output_filename = f"{filename.replace('.pdf', '')}.txt"
        output_path = os.path.join(output_folder, output_filename)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(clean_text)

        print(f"Saved to: {output_path}")


convert_all_pdfs_in_folder('../../data/raw-data/meds', '../../data/text-data/meds')
