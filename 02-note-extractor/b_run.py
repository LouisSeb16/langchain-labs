from pathlib import Path

from extractor import build_extractor
from schema import MeetingNote

extractor = build_extractor()

paths = sorted(Path(__file__).parent.glob("notes/*.txt"))
if not paths:
    raise SystemExit("No .txt files found in 02-note-extractor/notes/")

inputs = [{"note": path.read_text(encoding="utf-8")} for path in paths]
results = extractor.batch(inputs)

for path, result in zip(paths, results):
    print(f"=== {path.name} ===")
    if not isinstance(result, MeetingNote):
        print(f"Could not extract: {result}\n")
        continue
    print(result.title)
    print(result.summary)
    print("Decisions:", result.decisions or "none")
    print("Open questions:", result.open_questions or "none")
    for item in result.action_items:
        print(f"  - {item.task} (owner: {item.owner or '?'}, due: {item.due or '?'})")
    print()