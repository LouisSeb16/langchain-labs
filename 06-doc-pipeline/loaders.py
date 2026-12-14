from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


def load_document(path: str) -> list[Document]:
    file = Path(path)
    suffix = file.suffix.lower()

    if suffix in (".md", ".txt"):
        text = file.read_text(encoding="utf-8")
        return [Document(page_content=text, metadata={"source": file.name})]

    if suffix == ".pdf":
        reader = PdfReader(file)
        documents = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": file.name, "page": number},
                    )
                )
        return documents

    raise ValueError(f"Unsupported file type: {suffix}")