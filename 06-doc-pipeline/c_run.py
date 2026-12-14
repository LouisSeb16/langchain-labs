import sys

from loaders import load_document
from summarizer import summarize

if len(sys.argv) < 2:
    raise SystemExit("Usage: uv run python 06-doc-pipeline/c_run.py PATH_TO_FILE")

documents = load_document(sys.argv[1])
total_chars = sum(len(document.page_content) for document in documents)
print(f"Loaded {len(documents)} document(s), {total_chars} characters.\n")

final, partials = summarize(documents)

print(f"{len(partials)} chunk summaries (map step):\n")
for number, summary in enumerate(partials, start=1):
    print(f"Part {number}: {summary}\n")

print("FINAL SUMMARY (reduce step):")
print(final)