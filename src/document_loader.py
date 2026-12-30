
import csv
from pathlib import Path

import fitz
from docx import Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".csv"}


def detect_domain(file_path):
    folder = file_path.parent.name.lower()

    if folder in ("pdf", "word"):
        return "scientific_research"

    if folder == "csv":
        return "employee_information"

    return "unknown"


def load_pdf(file_path):
    records = []

    with fitz.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                records.append({
                    "text": text,
                    "page": page_number
                })

    return records


def load_docx(file_path):
    records = []

    document = Document(file_path)

    for paragraph_number, paragraph in enumerate(
        document.paragraphs, start=1
    ):
        text = paragraph.text.strip()

        if text:
            records.append({
                "text": text,
                "paragraph": paragraph_number
            })

    # Also extract Word tables.
    for table_number, table in enumerate(
        document.tables, start=1
    ):
        for row_number, row in enumerate(
            table.rows, start=1
        ):
            values = [
                cell.text.strip()
                for cell in row.cells
            ]

            text = " | ".join(v for v in values if v)

            if text:
                records.append({
                    "text": text,
                    "table": table_number,
                    "row": row_number
                })

    return records


def load_csv(file_path):
    records = []

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row_number, row in enumerate(reader, start=2):

            text = "; ".join(
                f"{key}: {value}"
                for key, value in row.items()
                if key and value is not None and str(value).strip()
            )

            if text.strip():
                records.append({
                    "text": text,
                    "row": row_number
                })

    return records


def load_document(file_path):
    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    if extension == ".docx":
        return load_docx(file_path)

    if extension == ".csv":
        return load_csv(file_path)

    raise ValueError(
        f"Unsupported file format: {extension}"
    )


def discover_documents(data_directory):
    data_directory = Path(data_directory)

    files = []

    for file_path in data_directory.rglob("*"):
        if (
            file_path.is_file()
            and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
            and not file_path.name.startswith("~$")
        ):
            files.append(file_path)

    return sorted(files)
