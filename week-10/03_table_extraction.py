import pymupdf
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
DOCUMENT_PATH = BASE_DIR / "documents" / "ramayana.pdf"


def extraction_table():
    tables = []
    with pymupdf.open(DOCUMENT_PATH) as document:
        for page_number, page in enumerate(document, start=1):
            # Detect tables on the current page
            detected_table = page.find_tables()
            for table in detected_table.tables:
                # Extract table cells into rows
                rows = table.extract()
                table_data = {
                    "page_number": page_number,
                    "source": DOCUMENT_PATH.name,
                    "rows": rows
                }
                tables.append(table_data)
    return tables


if __name__ == "__main__":
    tables = extraction_table()
    print("Total tables found:", len(tables))
    for table in tables[:5]:
        print("\n" + "=" * 40)
        print("Page:", table["page_number"])
        print("Source:", table["source"])
        for row in table["rows"]:
            print(row)