from b_vectordb import VectorDB, load_chunks
from d_metrics import evaluate
from g_dataset2 import EVAL_SET2, EVAL_HARD, NO_ANSWER2

chunks = load_chunks("handbook2.md")
db = VectorDB()
db.add(chunks)
db.dims = 256
EVAL_ALL = EVAL_SET2 + EVAL_HARD
NO_LIMIT = float("-inf")


def top_score(question):
    return db.search(question, k=1, threshold=NO_LIMIT)[0][0]


answerable = sorted(top_score(i["question"]) for i in EVAL_ALL)
unanswerable = sorted((top_score(q) for q in NO_ANSWER2), reverse=True)
print("Lowest 5 best-scores among answerable questions:", [round(s, 3) for s in answerable[:5]])
print("Best-scores of the unanswerable questions:      ", [round(s, 3) for s in unanswerable])

print("\nthreshold | precision recall | unanswerable correctly empty")
for i in range(0, 11):
    thr = 0.60 + i * 0.02
    p, r, _, _ = evaluate(db, chunks, 3, thr, eval_set=EVAL_ALL)
    empty = sum(1 for q in NO_ANSWER2 if not db.search(q, k=3, threshold=thr))
    print(f"   {thr:.2f}   |   {p:.2f}     {r:.2f}  |  {empty} of {len(NO_ANSWER2)}")