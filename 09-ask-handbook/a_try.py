from rag_core import build_db, retrieve, answer

db = build_db()

for question in [
    "Can I take a paid sabbatical after six years at the company?",
    "How do I get a visitor into the building?",
    "What is the dress code?",
]:
    for rerank in (False, True):
        sources = retrieve(db, question, rerank=rerank)
        print(f"\nQ: {question}   [rerank={'on' if rerank else 'off'}]")
        for n, s in enumerate(sources, start=1):
            print(f"  [{n}] {s.score:.3f}  {s.title}")
        print("  A:", answer(question, sources))