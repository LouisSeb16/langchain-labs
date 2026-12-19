from b_vectordb import VectorDB, load_chunks
from c_dataset import EVAL_SET, NO_ANSWER
from d_metrics import evaluate

chunks = load_chunks("handbook.md")
db = VectorDB()
db.add(chunks)


def top_score(question):
    hits = db.search(question, k=1, threshold=-1.0)  # -1.0 keeps everything
    return hits[0][0]


print("Best score per ANSWERABLE question (lowest first):")
for score, q in sorted((top_score(i["question"]), i["question"]) for i in EVAL_SET):
    print(f"  {score:.3f}  {q}")

print("\nBest score per UNANSWERABLE question (highest first):")
for score, q in sorted(((top_score(q), q) for q in NO_ANSWER), reverse=True):
    print(f"  {score:.3f}  {q}")

print("\nthreshold | precision recall  F1   MRR | unanswerable correctly empty")
for thr in [0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70]:
    p, r, f1, mrr = evaluate(db, chunks, k=3, threshold=thr)
    empty = sum(1 for q in NO_ANSWER if not db.search(q, k=3, threshold=thr))
    print(f"   {thr:.2f}   |   {p:.2f}     {r:.2f}   {f1:.2f}  {mrr:.2f} |  {empty} of {len(NO_ANSWER)}")