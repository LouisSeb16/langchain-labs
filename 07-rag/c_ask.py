from pathlib import Path

from rag import build_rag, build_store

store = build_store(str(Path(__file__).parent / "handbook.md"))
rag = build_rag(store)

print("Ask about the handbook. Empty line quits.\n")

while True:
    question = input("Q: ").strip()
    if not question:
        break

    try:
        result = rag.invoke({"question": question})
    except Exception as error:
        print(f"Error: {type(error).__name__}: {error}\n")
        continue

    print(f"A: {result['answer']}\n")
    for number, document in enumerate(result["docs"], start=1):
        print(f"  [{number}] {document.page_content[:60]!r}")
    print()