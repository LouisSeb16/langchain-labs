import sys

from loaders import load_document

if len(sys.argv) < 2:
    raise SystemExit("Usage: uv run python 06-doc-pipeline/a_load.py PATH_TO_FILE")

documents = load_document(sys.argv[1])
print(f"{len(documents)} document(s)\n")

for document in documents[:3]:
    preview = document.page_content[:80].replace("\n", " ")
    print(document.metadata, "|", len(document.page_content), "chars |", preview)