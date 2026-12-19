from b_vectordb import VectorDB, load_chunks
from d_metrics import evaluate
from g_dataset2 import EVAL_SET2, EVAL_HARD

chunks = load_chunks("handbook2.md")
titles = [c.split(":")[0] for c in chunks]
db = VectorDB()
db.add(chunks)
EVAL_ALL = EVAL_SET2 + EVAL_HARD

print("Questions where the right chunk was NOT ranked first (k=3):")
misses = 0
for item in EVAL_ALL:
    hits = db.search(item["question"], k=3, threshold=-1.0)
    got = [chunks.index(text) for _, text in hits]
    if got[0] not in item["correct"]:
        misses += 1
        print(item["question"])
        print("   wanted:", [titles[i] for i in item["correct"]])
        print("   got:   ", [(titles[i], round(s, 3)) for i, (s, _) in zip(got, hits)])
print(f"{misses} of {len(EVAL_ALL)} questions missed at rank 1")

print("\n set    k | precision recall    F1    MRR")
for name, data in [("easy", EVAL_SET2), ("hard", EVAL_HARD), ("all", EVAL_ALL)]:
    for k in (1, 3):
        p, r, f1, mrr = evaluate(db, chunks, k, 0.0, eval_set=data)
        print(f" {name:<5} {k} |   {p:.2f}     {r:.2f}    {f1:.2f}   {mrr:.2f}")